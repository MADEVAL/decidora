"""Compare PHP Decidora inference with the Python reference."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decidora.data import RequestEncoder, load_jsonl  # noqa: E402
from decidora.inference import predict  # noqa: E402
from decidora.quantize import load_bundle_model  # noqa: E402
from decidora.tokenizer import load_tokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="PHP versus Python conformance.")
    parser.add_argument(
        "--bundle",
        default=str(ROOT / "fixtures" / "toy"),
    )
    parser.add_argument("--data", default=str(ROOT / "tests" / "data" / "tasks.jsonl"))
    parser.add_argument("--per-task", type=int, default=10)
    args = parser.parse_args()

    bundle = Path(args.bundle)
    model, config, _ = load_bundle_model(bundle)
    model.eval()
    tokenizer = load_tokenizer(bundle / "tokenizer.json")
    encoder = RequestEncoder(tokenizer, config)
    temperatures_path = bundle / "temperatures.json"
    temperatures = (
        json.loads(temperatures_path.read_text(encoding="utf-8"))
        if temperatures_path.is_file()
        else {}
    )

    examples = load_jsonl(args.data)
    grouped: dict[str, list] = defaultdict(list)
    for example in examples:
        if len(grouped[example.task]) < args.per_task:
            grouped[example.task].append(example)
    selected = [example for task in ("choice", "noul", "score", "span") for example in grouped[task]]

    payload = []
    for example in selected:
        question = {"type": example.task, "text": example.text, "options": example.options}
        payload.append({"state": example.state, "questions": [question]})

    command = [
        "php",
        "-d",
        "xdebug.mode=off",
        "-d",
        "ffi.enable=1",
        "-d",
        "opcache.enable_cli=1",
        "-d",
        "opcache.jit_buffer_size=64M",
        "-d",
        "opcache.jit=1255",
        str(Path(__file__).resolve().parent / "cli.php"),
        str(bundle),
    ]
    process = subprocess.run(
        command,
        input="\n".join(json.dumps(row, ensure_ascii=False) for row in payload) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    answers = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    if len(answers) != len(selected):
        raise SystemExit(f"PHP returned {len(answers)} answers for {len(selected)} cases")

    worst = 0.0
    for example, answer in zip(selected, answers):
        reference = predict(
            model,
            encoder,
            example,
            device="cpu",
            temperatures=temperatures if example.task in temperatures else None,
        )
        actual = answer[0]
        if example.task in ("choice", "score"):
            gap = float(
                np.max(
                    np.abs(
                        np.asarray(reference["probabilities"])
                        - np.asarray(actual["probabilities"])
                    )
                )
            )
        elif example.task == "noul":
            gap = abs(reference["p"] - actual["p"])
        else:
            gap = 0.0 if reference["tok"] == actual["tok"] else 1.0
            gap = max(gap, abs(reference["p_present"] - actual["p_present"]))
            gap = max(gap, abs(reference["p_span"] - actual["p_span"]))
        worst = max(worst, gap)
        print(f"{example.task:6s} gap={gap:.3e}")

    print(f"cases={len(selected)} max_gap={worst:.3e}")
    if worst > 1e-4:
        raise SystemExit("PHP conformance failed")


if __name__ == "__main__":
    main()
