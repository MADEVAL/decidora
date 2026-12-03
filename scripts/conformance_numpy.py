"""Compare NumPy q4 runtime against PyTorch bundle inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from decidora.data import RequestEncoder, load_jsonl  # noqa: E402
from decidora.inference import predict  # noqa: E402
from decidora.numpy_runtime import NumpyDecidora, predict_numpy, read_bundle_numpy  # noqa: E402
from decidora.quantize import load_bundle_model  # noqa: E402
from decidora.tokenizer import load_tokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Conformance between NumPy q4 and PyTorch bundle runtimes.")
    parser.add_argument("bundle")
    parser.add_argument("data")
    parser.add_argument("--tokenizer")
    parser.add_argument("--split", default="all")
    parser.add_argument("--limit", type=int, default=0, help="0 means every row")
    args = parser.parse_args()

    bundle = Path(args.bundle)
    torch_model, config, _ = load_bundle_model(bundle)
    torch_model.eval()
    tokenizer = load_tokenizer(args.tokenizer or str(bundle / "tokenizer.json"))
    encoder = RequestEncoder(tokenizer, config)
    state, numpy_config, _ = read_bundle_numpy(bundle)
    numpy_model = NumpyDecidora(state, numpy_config)

    examples = load_jsonl(args.data)
    if args.split and args.split != "all":
        examples = [example for example in examples if example.split == args.split]
    if args.limit:
        examples = examples[: args.limit]

    worst = 0.0
    for example in examples:
        reference = predict(torch_model, encoder, example, device="cpu")
        actual = predict_numpy(numpy_model, encoder, example)
        if example.task in ("choice", "score"):
            gap = float(np.max(np.abs(np.asarray(reference["probabilities"]) - np.asarray(actual["probabilities"]))))
        elif example.task == "noul":
            gap = abs(reference["p"] - actual["p"])
        else:
            gap = 1.0 if reference["tok"] != actual["tok"] else abs(reference["p_span"] - actual["p_span"])
        worst = max(worst, gap)
        print(f"{example.task:6s} gap={gap:.3e} ref={reference.get('pick', reference.get('p', reference.get('tok')))}")
    print(f"examples={len(examples)} max_gap={worst:.3e}")
    if worst > 1e-4:
        raise SystemExit("conformance failed: max_gap > 1e-4")


if __name__ == "__main__":
    main()
