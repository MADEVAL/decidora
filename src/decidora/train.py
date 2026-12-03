"""Training loop for Decidora with validation, schedules and AMP."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import DecidoraConfig
from .data import Example, RequestEncoder, TaskBatchSampler, collate, load_jsonl
from .electra import electra_config, initialize_from_electra, load_electra_state
from .model import DecidoraModel
from .tokenizer import CharTokenizer, load_tokenizer
from .validate import assert_valid, validate_examples


def build_tokenizer(path: str | None, texts: list[str]):
    if path:
        return load_tokenizer(path)
    return CharTokenizer.from_texts(texts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Decidora model on JSONL data.")
    parser.add_argument("data", nargs="+", help="one or more JSONL files with state, task, text, options and label")
    parser.add_argument("--tokenizer", help="WordPiece tokenizer JSON; omit for a character fallback")
    parser.add_argument("--electra-init", help="ELECTRA pytorch_model.bin for encoder initialization")
    parser.add_argument("--electra-config", help="ELECTRA config.json; required with --electra-init")
    parser.add_argument("--init", help="Decidora checkpoint to initialize model weights")
    parser.add_argument("--task", choices=["choice", "noul", "score", "span"], help="train one task only")
    parser.add_argument("--split", default="train", help="train/dev/test, or 'all'")
    parser.add_argument("--val-data", nargs="*", default=None, help="JSONL files for validation")
    parser.add_argument("--val-split", default="dev", help="split used for validation")
    parser.add_argument("--skip-invalid", action="store_true", help="drop examples that fail validation")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--tiny", action="store_true", help="small model for pipeline checks")
    size.add_argument("--medium", action="store_true", help="medium model for CPU training")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, help="override config dropout")
    parser.add_argument("--ordinal-weight", type=float, help="override score ordinal loss weight")
    parser.add_argument("--num-heads", type=int, help="override attention heads (A1 experiment)")
    parser.add_argument("--state-max", type=int, help="override state tokens and question position base (A5)")
    parser.add_argument("--span-max", type=int, help="override the maximum span length")
    parser.add_argument("--span-v2", action="store_true", help="question-conditioned span head (H0)")
    parser.add_argument("--span-joint", action="store_true", help="joint state+question span encoder (S1)")
    parser.add_argument(
        "--span-batch",
        action="store_true",
        help="non-joint span encoder with null head; enables batched multi-span inference",
    )
    parser.add_argument(
        "--separate-positions",
        action="store_true",
        help="separate position tables for state and question (A0)",
    )
    parser.add_argument("--max-positions", type=int, help="override the position table size")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0, help="validation interval in steps; 0 means every epoch")
    parser.add_argument("--patience", type=int, default=0, help="early stop after N validations without improvement")
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--lr-schedule", choices=["none", "cosine", "linear"], default="cosine")
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--freeze-bottom", type=int, default=0, help="freeze the first N transformer blocks")
    parser.add_argument("--save-best", action="store_true", help="keep the best validation checkpoint")
    parser.add_argument(
        "--task-quotas",
        help="task sampling weights, e.g. choice=25,noul=25,score=15,span=35",
    )
    parser.add_argument(
        "--noul-source-quotas",
        help="noul source sampling weights, e.g. sms_spam=20,trec07=25,enron_spam_data=20",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="exponential moving average decay; 0 disables EMA",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--shuffle-choice-options",
        action="store_true",
        help="randomize option order for choice rows and remap labels",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="artifacts/decidora.pt")
    return parser.parse_args()


def parse_task_quotas(value: str | None) -> dict[str, float] | None:
    if not value:
        return None
    quotas: dict[str, float] = {}
    for item in value.split(","):
        name, _, weight = item.partition("=")
        name = name.strip()
        if not name or not weight.strip():
            raise SystemExit(f"bad --task-quotas item: {item!r}")
        quotas[name] = float(weight)
    if not quotas or sum(quotas.values()) <= 0:
        raise SystemExit("--task-quotas needs at least one positive weight")
    return quotas


def filter_split(examples: list[Example], split: str, task: str | None) -> list[Example]:
    if task:
        examples = [example for example in examples if example.task == task]
    if split and split != "all":
        examples = [example for example in examples if example.split == split]
    return examples


def shuffle_choice_options(examples: list[Example], seed: int) -> list[Example]:
    """Randomize choice option order and remap the gold option index."""

    rng = random.Random(seed)
    result: list[Example] = []
    for example in examples:
        if example.task != "choice" or len(example.options) < 2:
            result.append(example)
            continue
        order = list(range(len(example.options)))
        rng.shuffle(order)
        options = [example.options[index] for index in order]
        label = example.label
        if isinstance(label, int):
            label = order.index(label)
        result.append(replace(example, options=options, label=label))
    return result


def build_config(args: argparse.Namespace, tokenizer) -> DecidoraConfig:
    config = _build_config(args, tokenizer)
    changes: dict[str, object] = {}
    if args.ordinal_weight is not None:
        changes["ordinal_weight"] = args.ordinal_weight
    if args.num_heads is not None:
        changes["num_heads"] = args.num_heads
    if args.state_max is not None:
        changes["state_max"] = args.state_max
        if not args.separate_positions:
            changes["p_q"] = args.state_max
    if args.span_max is not None:
        changes["span_max"] = args.span_max
    if args.span_v2:
        changes["span_v2"] = True
    if args.span_joint:
        changes["span_joint"] = True
    if args.span_batch:
        changes["span_joint"] = False
        changes["span_v2"] = True
        changes["span_null"] = True
    if args.separate_positions:
        changes["separate_positions"] = True
    if args.max_positions is not None:
        changes["max_positions"] = args.max_positions
    return replace(config, **changes) if changes else config


def _build_config(args: argparse.Namespace, tokenizer) -> DecidoraConfig:
    if args.electra_init:
        if not args.electra_config:
            raise SystemExit("--electra-init needs --electra-config")
        config = electra_config(args.electra_config, tokenizer.vocab_size)
        if args.dropout is not None:
            config = replace(config, dropout=args.dropout)
        return config

    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu")
        config = DecidoraConfig(**checkpoint["config"])
        if args.dropout is not None:
            config = replace(config, dropout=args.dropout)
        return config

    base = DecidoraConfig()
    if args.tiny:
        base = replace(
            base,
            emb_dim=32,
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            head_dim=32,
            ff_size=128,
            dropout=0.0,
        )
    elif args.medium:
        base = replace(
            base,
            emb_dim=64,
            hidden_size=128,
            num_layers=4,
            num_heads=4,
            head_dim=64,
            ff_size=384,
            dropout=0.1,
        )
    config = replace(base, vocab_size=tokenizer.vocab_size)
    if args.dropout is not None:
        config = replace(config, dropout=args.dropout)
    return config


def make_loader(
    examples: list[Example],
    encoder: RequestEncoder,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    device: torch.device,
    task_quotas: dict[str, float] | None = None,
    groups: list[str] | None = None,
) -> DataLoader:
    encoded = [encoder.encode(example) for example in examples]
    sampler = TaskBatchSampler(
        [example.task for example in examples],
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        task_quotas=task_quotas if shuffle else None,
        groups=groups if shuffle else None,
    )
    return DataLoader(
        encoded,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )


@torch.no_grad()
def evaluate_loss(
    model: DecidoraModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    was_training = model.training
    model.eval()
    total, weight = 0.0, 0
    try:
        for batch in loader:
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss, _ = model.compute_loss(batch)
            size = int(batch.input_ids.shape[0])
            total += float(loss) * size
            weight += size
    finally:
        if was_training:
            model.train()
    return total / max(weight, 1)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    total_steps: int,
):
    if args.lr_schedule == "none" or total_steps <= 0:
        return None
    warmup = max(1, int(total_steps * args.warmup_frac)) if args.warmup_frac > 0 else 0
    floor = args.min_lr_ratio

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        progress = min(max(progress, 0.0), 1.0)
        if args.lr_schedule == "cosine":
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * (1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def main() -> None:
    args = parse_args()
    if args.span_joint and args.span_batch:
        raise SystemExit("use --span-joint or --span-batch, not both")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    examples: list[Example] = []
    for path in args.data:
        examples.extend(load_jsonl(path))
    examples = filter_split(examples, args.split, args.task)
    if not examples:
        raise SystemExit("no training examples after the split filter")

    texts = [example.state for example in examples]
    texts += [example.text for example in examples]
    texts += [option for example in examples for option in example.options]
    if not args.tokenizer and args.init:
        candidate = Path(args.init).with_name(Path(args.init).stem + ".tokenizer.json")
        if candidate.exists():
            args.tokenizer = str(candidate)
    if args.electra_init and not args.tokenizer:
        raise SystemExit("--electra-init needs a WordPiece --tokenizer")
    tokenizer = build_tokenizer(args.tokenizer, texts)
    config = build_config(args, tokenizer)
    encoder = RequestEncoder(tokenizer, config)

    if args.skip_invalid:
        issues = validate_examples(examples, encoder)
        bad = {issue.index for issue in issues}
        if bad:
            print(f"skipping {len(bad)} invalid examples", flush=True)
            examples = [example for index, example in enumerate(examples) if index not in bad]
    else:
        assert_valid(examples, encoder)
    if not examples:
        raise SystemExit("no valid training examples")
    if args.shuffle_choice_options:
        examples = shuffle_choice_options(examples, args.seed)

    counts: dict[str, int] = {}
    for example in examples:
        counts[example.task] = counts.get(example.task, 0) + 1
    print(f"train examples={len(examples)} {counts}", flush=True)

    model = DecidoraModel(config)
    if args.electra_init:
        state = load_electra_state(args.electra_init)
        report = initialize_from_electra(model, state)
        print(f"electra init: {report}", flush=True)
    elif args.init:
        initial = torch.load(args.init, map_location="cpu")
        state = dict(initial["model"])
        old_config = initial.get("config", {})
        old_position = None
        if config.separate_positions and "position.weight" in state:
            old_position = state.pop("position.weight")
        try:
            model.load_state_dict(state)
            missing: list[str] = []
        except RuntimeError:
            missing, unexpected = model.load_state_dict(state, strict=False)
            allowed = {key for key in missing if key.startswith("span.")}
            if config.separate_positions:
                allowed |= {"state_position.weight", "question_position.weight"}
            if unexpected or any(key not in allowed for key in missing):
                raise SystemExit(
                    f"incompatible init: missing={missing} unexpected={unexpected}"
                )
            print(f"initialized from {args.init}; new modules: {missing}", flush=True)
        if old_position is not None:
            with torch.no_grad():
                rows = min(old_position.shape[0], model.state_position.weight.shape[0])
                model.state_position.weight[:rows].copy_(old_position[:rows])
                old_p_q = int(old_config.get("p_q", config.p_q))
                tail = old_position[old_p_q:]
                count = min(tail.shape[0], model.question_position.weight.shape[0])
                model.question_position.weight[:count].copy_(tail[:count])
            print(f"remapped positions: question base {old_p_q} -> 0", flush=True)
        if missing == []:
            print(f"initialized from {args.init}", flush=True)
    model.to(device)

    if args.freeze_embeddings:
        modules = [model.word, model.emb_norm, model.proj]
        if config.separate_positions:
            modules.extend([model.state_position, model.question_position])
        else:
            modules.append(model.position)
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        model.type0.requires_grad_(False)
    for index in range(min(args.freeze_bottom, len(model.blocks))):
        for parameter in model.blocks[index].parameters():
            parameter.requires_grad_(False)

    task_quotas = parse_task_quotas(args.task_quotas)
    noul_quotas = parse_task_quotas(args.noul_source_quotas)
    if task_quotas and noul_quotas:
        raise SystemExit("use either --task-quotas or --noul-source-quotas, not both")
    sampler_groups: list[str] | None = None
    if noul_quotas:
        if any(example.task != "noul" for example in examples):
            raise SystemExit("--noul-source-quotas requires --task noul data")
        sampler_groups = [example.source or "unknown" for example in examples]
        task_quotas = noul_quotas
        source_counts: dict[str, int] = {}
        for group in sampler_groups:
            source_counts[group] = source_counts.get(group, 0) + 1
        print(f"noul sources={source_counts}", flush=True)
    ema_model: DecidoraModel | None = None
    if args.ema_decay > 0:
        if not 0.0 <= args.ema_decay < 1.0:
            raise SystemExit("--ema-decay must be in [0, 1)")
        ema_model = DecidoraModel(config).to(device)
        ema_model.load_state_dict(model.state_dict())
        for parameter in ema_model.parameters():
            parameter.requires_grad_(False)
        ema_model.eval()
        print(f"ema enabled decay={args.ema_decay}", flush=True)

    train_loader = make_loader(
        examples,
        encoder,
        args.batch_size,
        True,
        args.seed,
        args.num_workers,
        device,
        task_quotas=task_quotas,
        groups=sampler_groups,
    )
    val_examples: list[Example] = []
    if args.val_data:
        raw_val: list[Example] = []
        for path in args.val_data:
            raw_val.extend(load_jsonl(path))
        val_examples = filter_split(raw_val, args.val_split, args.task)
        if args.skip_invalid:
            issues = validate_examples(val_examples, encoder)
            bad = {issue.index for issue in issues}
            val_examples = [example for index, example in enumerate(val_examples) if index not in bad]
        else:
            assert_valid(val_examples, encoder)
    val_loader = (
        make_loader(
            val_examples, encoder, args.batch_size, False, args.seed, args.num_workers, device
        )
        if val_examples
        else None
    )
    if val_loader is not None:
        print(f"val examples={len(val_examples)}", flush=True)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps) if total_steps else args.max_steps
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(optimizer, args, total_steps)

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_output = output.with_name(output.stem + ".tokenizer.json")
    last_output = output.with_name(output.stem + "_last" + output.suffix)
    best_val = math.inf
    bad_evals = 0
    last_eval_step = 0

    def save(path: Path, step: int, epoch: int, val_loss: float | None) -> None:
        saved_model = ema_model if ema_model is not None else model
        torch.save(
            {
                "model": saved_model.state_dict(),
                "config": config.to_dict(),
                "step": step,
                "epoch": epoch,
                "val_loss": val_loss,
                "ema_decay": args.ema_decay if ema_model is not None else None,
            },
            path,
        )
        tokenizer.save(tokenizer_output)

    def validate(step: int, epoch: int) -> bool:
        nonlocal best_val, bad_evals, last_eval_step
        if val_loader is None:
            return False
        last_eval_step = step
        validated = ema_model if ema_model is not None else model
        value = evaluate_loss(validated, val_loader, device, use_amp, amp_dtype)
        improved = value < best_val - args.min_delta
        print(f"val step={step} epoch={epoch} loss={value:.4f} best={best_val:.4f}", flush=True)
        if improved:
            best_val = value
            bad_evals = 0
            if args.save_best:
                save(output, step, epoch, value)
                print(f"saved best checkpoint to {output}", flush=True)
        else:
            bad_evals += 1
        return args.patience > 0 and bad_evals >= args.patience

    step = 0
    epoch = 0
    stopped = False
    model.train()
    try:
        for epoch in range(1, args.epochs + 1):
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, terms = model.compute_loss(batch)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if ema_model is not None:
                    with torch.no_grad():
                        for ema_parameter, parameter in zip(
                            ema_model.parameters(), model.parameters()
                        ):
                            ema_parameter.mul_(args.ema_decay).add_(
                                parameter.detach(), alpha=1.0 - args.ema_decay
                            )
                        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
                            ema_buffer.copy_(buffer)

                step += 1
                if args.log_every and step % args.log_every == 0:
                    print(
                        f"epoch={epoch} step={step} task={batch.task} "
                        f"loss={loss.item():.4f} lr={optimizer.param_groups[0]['lr']:.2e}",
                        flush=True,
                    )
                if args.save_every and step % args.save_every == 0:
                    save(last_output, step, epoch, None)
                    print(f"saved checkpoint at step {step}", flush=True)
                if args.eval_every and step - last_eval_step >= args.eval_every:
                    if validate(step, epoch):
                        stopped = True
                        break
                if args.max_steps and step >= args.max_steps:
                    stopped = True
                    break
            if stopped:
                break
            if args.eval_every == 0 and val_loader is not None:
                if validate(step, epoch):
                    break
    finally:
        if val_loader is None or not args.save_best:
            save(output, step, epoch, None if val_loader is None else best_val)
            print(f"saved {output} after {step} steps", flush=True)
        else:
            save(last_output, step, epoch, best_val)
            print(f"saved best {output} and last {last_output}", flush=True)
        print(f"saved {tokenizer_output}", flush=True)


if __name__ == "__main__":
    main()
