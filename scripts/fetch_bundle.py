"""Download a Decidora bundle from an access-controlled URL and verify hashes.

Weights are not distributed with this repository. This helper only fetches files
from a base URL you were given and checks them against docs/checksums-stage18.txt.

    python scripts/fetch_bundle.py --url https://example.com/stage18/int8
    python scripts/fetch_bundle.py --url https://example.com/stage18/int8 \
        --guard-url https://example.com/stage18/guard
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INT8_FILES = ["meta.json", "model.bin", "tokenizer.json", "temperatures.json"]
GUARD_FILES = ["meta.json", "model.bin", "calibration.json", "policy.json"]


def load_hashes(path: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not path.is_file():
        return hashes
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            hashes[Path(parts[1]).name] = parts[0].lower()
    return hashes


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, expected: str | None, force: bool) -> None:
    if target.is_file() and not force:
        if expected is None or sha256(target) == expected:
            print(f"keep {target}")
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "decidora-fetch/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        with tempfile.NamedTemporaryFile(delete=False, dir=target.parent) as handle:
            shutil.copyfileobj(response, handle)
            temporary = Path(handle.name)
    actual = sha256(temporary)
    if expected is not None and actual != expected:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"{target.name}: sha256 {actual} does not match {expected}")
    temporary.replace(target)
    print(f"wrote {target} ({target.stat().st_size} bytes)")


def fetch(base: str, dest: Path, names: list[str], hashes: dict[str, str], force: bool) -> None:
    base = base.rstrip("/")
    for name in names:
        download(f"{base}/{name}", dest / name, hashes.get(name), force)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="base URL of the int8 bundle")
    parser.add_argument(
        "--dest",
        type=Path,
        default=ROOT / "demo" / "models" / "decidora-13.8m-stage18" / "int8",
    )
    parser.add_argument("--guard-url", help="base URL of the Guard bundle")
    parser.add_argument(
        "--guard-dest",
        type=Path,
        default=ROOT / "demo" / "models" / "decidora-13.8m-stage18" / "guard",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=ROOT / "docs" / "checksums-stage18.txt",
    )
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    hashes = load_hashes(args.checksums)
    if not hashes:
        print(f"warning: no checksums at {args.checksums}", file=sys.stderr)

    fetch(args.url, args.dest, INT8_FILES, hashes, args.force)
    if args.guard_url:
        fetch(args.guard_url, args.guard_dest, GUARD_FILES, hashes, args.force)


if __name__ == "__main__":
    main()
