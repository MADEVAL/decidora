"""Reproducible installer for the Decidora stack.

Installs Python packages only. It never downloads model weights.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
CUDA_INDEX = "https://download.pytorch.org/whl/cu130"
TORCH_CUDA = "torch==2.12.1+cu130"


def run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.check_call(command)


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def main() -> None:
    parser = argparse.ArgumentParser(description="Install Decidora Python dependencies.")
    parser.add_argument("--cpu", action="store_true", help="install CPU torch")
    parser.add_argument("--cuda", action="store_true", help="install CUDA torch")
    parser.add_argument("--skip-torch", action="store_true", help="keep the current torch")
    parser.add_argument("--no-venv", action="store_true", help="install into the current interpreter")
    args = parser.parse_args()

    if args.cpu and args.cuda:
        raise SystemExit("choose --cpu or --cuda, not both")

    in_venv = sys.prefix != sys.base_prefix
    python = Path(sys.executable)
    if not args.no_venv and not in_venv:
        if not VENV.exists():
            run([str(python), "-m", "venv", str(VENV)])
        python = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    run([str(python), "-m", "pip", "install", "--upgrade", "pip"])

    use_cuda = args.cuda or (not args.cpu and has_nvidia())
    if not args.skip_torch:
        if use_cuda:
            try:
                run([str(python), "-m", "pip", "install", "--index-url", CUDA_INDEX, TORCH_CUDA])
            except subprocess.CalledProcessError:
                print("CUDA wheel install failed; falling back to the default torch wheel")
                run([str(python), "-m", "pip", "install", "torch>=2.2"])
        else:
            run([str(python), "-m", "pip", "install", "torch>=2.2"])

    run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "numpy",
            "tokenizers",
            "pytest",
        ]
    )
    run([str(python), "-m", "pip", "install", "-e", str(ROOT), "--no-deps"])

    print("\nInstalled Python packages. Model files were not downloaded or installed.")
    print(f"python: {python}")
    if has_nvidia():
        print("nvidia-smi: found")
    print("\nNext:")
    print(f"  {python} scripts/make_toy_bundle.py fixtures/toy")
    print(f"  {python} -m pytest -q")


if __name__ == "__main__":
    main()
