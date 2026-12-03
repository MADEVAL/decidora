"""Small command-line front end for exported Decidora bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import Example, RequestEncoder
from .inference import answer, predict
from .policy import apply_policy, load_policy
from .quantize import load_bundle_model
from .tokenizer import load_tokenizer


def load(path: str | Path, device: str | torch.device | None = None):
    bundle = Path(path)
    model, config, _ = load_bundle_model(bundle)
    if device is not None:
        model.to(device)
    model.eval()
    tokenizer = load_tokenizer(bundle / "tokenizer.json")
    temperatures = None
    if (bundle / "temperatures.json").exists():
        temperatures = json.loads((bundle / "temperatures.json").read_text(encoding="utf-8"))
    return model, RequestEncoder(tokenizer, config), temperatures


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer typed questions with a Decidora bundle.")
    parser.add_argument("bundle", help="directory with meta.json, model.bin and tokenizer.json")
    parser.add_argument("--state", required=True, help="message text")
    parser.add_argument("--question", required=True, help="JSON file or inline JSON with one question")
    parser.add_argument("--multi", action="store_true", help="JSON file contains a list of questions")
    parser.add_argument("--qvec", action="store_true", help="include the question vector in the output")
    parser.add_argument("--policy", help="operating point JSON with thresholds and abstention")
    parser.add_argument("--family", help="message family for a per-family threshold")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    inline = args.question.lstrip().startswith(("{", "["))
    raw = args.question if inline else Path(args.question).read_text(encoding="utf-8")
    payload = json.loads(raw)
    items = payload if args.multi else [payload]
    questions = [
        Example(
            state=args.state,
            task=item.get("task") or item.get("type"),
            text=item.get("text") or item.get("question", ""),
            options=item.get("options", []),
            label=None,
        )
        for item in items
    ]
    model, encoder, temperatures = load(args.bundle, args.device)
    if args.multi:
        result = answer(
            model,
            encoder,
            args.state,
            questions,
            device=args.device,
            temperatures=temperatures,
        )
    else:
        result = predict(
            model,
            encoder,
            questions[0],
            device=args.device,
            temperatures=temperatures,
        )
    policy = load_policy(args.policy) if args.policy else None
    if isinstance(result, list):
        result = [apply_policy(item, policy, args.family) for item in result]
        if not args.qvec:
            for item in result:
                item.pop("qvec", None)
    else:
        result = apply_policy(result, policy, args.family)
        if not args.qvec:
            result.pop("qvec", None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
