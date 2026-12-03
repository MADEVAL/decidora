"""Domain-adaptive masked-language pretraining for Decidora.

The encoder is trained on unlabeled English text with a temporary MLM head.
Only the encoder weights are saved, so the normal typed heads stay untouched.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import DecidoraConfig
from .model import DecidoraModel
from .tokenizer import load_tokenizer


class MaskedText(Dataset):
    def __init__(
        self,
        texts: list[str],
        tokenizer,
        *,
        max_len: int = 128,
        mask_prob: float = 0.15,
    ) -> None:
        self.mask_id = tokenizer.token_to_id("[MASK]") or tokenizer.unk_id
        self.state_id = tokenizer.token_to_id("<state>") or tokenizer.token_to_id("[CLS]")
        self.pad_id = tokenizer.pad_id
        self.mask_prob = mask_prob
        self.items: list[list[int]] = []
        for text in texts:
            ids = tokenizer.encode(text)[: max_len - 1]
            if len(ids) >= 2:
                self.items.append(ids)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        ids = [self.state_id] + self.items[index]
        rng = random.Random(index)
        masked = list(ids)
        labels = [-100] * len(ids)
        positions = [i for i in range(1, len(ids)) if rng.random() < self.mask_prob]
        if not positions:
            positions = [rng.randrange(1, len(ids))]
        for position in positions:
            labels[position] = ids[position]
            masked[position] = self.mask_id
        return masked, labels


def collate(batch, pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention = torch.zeros((len(batch), max_len), dtype=torch.long)
    positions = torch.zeros((len(batch), max_len), dtype=torch.long)
    for row, (ids, row_labels) in enumerate(batch):
        length = len(ids)
        input_ids[row, :length] = torch.tensor(ids)
        labels[row, :length] = torch.tensor(row_labels)
        attention[row, :length] = 1
        positions[row, :length] = torch.arange(length)
    return input_ids, labels, attention, positions


def load_corpus(path: str) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DAPT MLM pretraining for Decidora.")
    parser.add_argument("corpus")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--output", default="artifacts/decidora_dapt.pt")
    parser.add_argument("--val-corpus")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    checkpoint = torch.load(args.init, map_location="cpu")
    config = DecidoraConfig(**checkpoint["config"])
    tokenizer = load_tokenizer(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise SystemExit("tokenizer vocab_size does not match the checkpoint")
    model = DecidoraModel(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    head = nn.Linear(config.hidden_size, config.vocab_size, bias=False).to(device)
    nn.init.normal_(head.weight, std=0.02)

    texts = load_corpus(args.corpus)
    dataset = MaskedText(texts, tokenizer, max_len=config.state_max)
    print(f"dapt texts={len(texts)} usable={len(dataset)}", flush=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_id),
    )
    val_loader = None
    if args.val_corpus:
        val_dataset = MaskedText(load_corpus(args.val_corpus), tokenizer, max_len=config.state_max)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=lambda batch: collate(batch, tokenizer.pad_id),
        )

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16
    step = 0
    model.train()
    try:
        for epoch in range(1, args.epochs + 1):
            for input_ids, labels, attention, positions in loader:
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                attention = attention.to(device)
                positions = positions.to(device)
                blocks = torch.zeros_like(input_ids)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    hidden = model.encode(input_ids, positions, blocks, attention)
                    loss = F.cross_entropy(head(hidden).view(-1, config.vocab_size), labels.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
                optimizer.step()
                step += 1
                if args.log_every and step % args.log_every == 0:
                    print(f"epoch={epoch} step={step} mlm_loss={loss.item():.4f}", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
            if args.max_steps and step >= args.max_steps:
                break
    finally:
        model.eval()
        val_loss = math.nan
        if val_loader is not None:
            total, weight = 0.0, 0
            with torch.no_grad():
                for input_ids, labels, attention, positions in val_loader:
                    input_ids = input_ids.to(device)
                    labels = labels.to(device)
                    attention = attention.to(device)
                    positions = positions.to(device)
                    blocks = torch.zeros_like(input_ids)
                    hidden = model.encode(input_ids, positions, blocks, attention)
                    loss = F.cross_entropy(head(hidden).view(-1, config.vocab_size), labels.view(-1))
                    total += float(loss) * input_ids.shape[0]
                    weight += input_ids.shape[0]
            val_loss = total / max(weight, 1)
            print(f"dapt val mlm_loss={val_loss:.4f}", flush=True)

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "config": config.to_dict(),
                "step": step,
                "dapt_loss": val_loss,
            },
            output,
        )
        tokenizer.save(output.with_name(output.stem + ".tokenizer.json"))
        print(f"saved {output} after {step} steps", flush=True)


if __name__ == "__main__":
    main()
