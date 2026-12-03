"""Shared helpers for downloading and normalizing public corpora.

Importers keep the corpus-specific parsing. This module only provides the
common download, text cleaning, deterministic split and JSONL output paths so
every importer behaves the same on Windows and Linux.
"""

from __future__ import annotations

import email
import hashlib
import html
import io
import json
import re
import ssl
import tarfile
import urllib.error
import urllib.request
import zipfile
from email import policy
from pathlib import Path
from typing import Iterable, Sequence

SPAM_QUESTION = "This message is spam."
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")


def fetch_bytes(url: str, *, sha256: str | None = None, timeout: int = 120) -> bytes:
    """Download a URL and optionally verify its SHA-256.

    Some corporate TLS proxies do not expose the intermediate CA that urllib
    trusts. When a content hash is pinned, a certificate failure is retried
    without verification because the hash still authenticates the bytes.
    Unpinned downloads always keep certificate verification enabled.
    """

    try:
        payload = urllib.request.urlopen(url, timeout=timeout).read()
    except urllib.error.URLError as exc:
        certificate_error = isinstance(
            getattr(exc, "reason", None), ssl.SSLCertVerificationError
        ) or "CERTIFICATE_VERIFY_FAILED" in str(exc)
        if not (certificate_error and sha256):
            raise
        context = ssl._create_unverified_context()
        payload = urllib.request.urlopen(url, timeout=timeout, context=context).read()

    if sha256:
        actual = hashlib.sha256(payload).hexdigest()
        if actual.lower() != sha256.lower():
            raise ValueError(f"sha256 mismatch for {url}: {actual} != {sha256}")
    return payload


def read_archive(path: str | Path | None, url: str, *, sha256: str | None = None) -> bytes:
    """Read a local archive when given, otherwise download it."""

    if path:
        return Path(path).read_bytes()
    return fetch_bytes(url, sha256=sha256)


def normalized_text(text: str) -> str:
    """Collapse whitespace and strip HTML for deduplication and training."""

    text = html.unescape(TAG.sub(" ", text))
    return SPACE.sub(" ", text).strip()


def message_text(message: email.message.Message, *, limit: int = 1000) -> str:
    """Extract visible plain text from a parsed email message."""

    parts: list[str] = []
    if message.is_multipart():
        for part in message.walk():
            if (
                part.get_content_type() == "text/plain"
                and part.get_content_disposition() != "attachment"
            ):
                try:
                    parts.append(part.get_content())
                except (LookupError, UnicodeDecodeError, AttributeError):
                    continue
    else:
        try:
            parts.append(message.get_content())
        except (LookupError, UnicodeDecodeError, AttributeError):
            payload = message.get_payload(decode=True)
            if payload:
                parts.append(payload.decode("utf-8", errors="replace"))
    text = normalized_text(" ".join(parts))
    if len(text) < 20:
        html_parts: list[str] = []
        for part in message.walk():
            if part.get_content_type() != "text/html":
                continue
            try:
                html_parts.append(part.get_content())
            except (LookupError, UnicodeDecodeError, AttributeError):
                payload = part.get_payload(decode=True)
                if payload:
                    html_parts.append(payload.decode("utf-8", errors="replace"))
        text = normalized_text(" ".join(html_parts))
    return text[:limit]


def parse_message(raw: bytes) -> email.message.Message:
    return email.message_from_bytes(raw, policy=policy.default)


def clean_email_bytes(raw: bytes, *, limit: int = 1000) -> str:
    return message_text(parse_message(raw), limit=limit)


def split_for(text: str) -> str:
    """Deterministic 80/10/10 split by content hash."""

    bucket = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket < 8:
        return "train"
    if bucket == 8:
        return "dev"
    return "test"


def split_for_group(group: str) -> str:
    """Deterministic split by campaign, thread or sender."""

    return split_for(group)


def noul_row(
    text: str,
    label: int,
    split: str,
    *,
    source: str,
    family: str | None = None,
    group: str | None = None,
    question: str = SPAM_QUESTION,
) -> dict:
    return {
        "state": text,
        "task": "noul",
        "text": question,
        "options": [],
        "label": int(label),
        "split": split,
        "source": source,
        "family": family,
        "group": group,
    }


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows with LF endings and return the row count."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def open_tar_bytes(payload: bytes, mode: str = "r:gz") -> tarfile.TarFile:
    return tarfile.open(fileobj=io.BytesIO(payload), mode=mode)


def open_zip_bytes(payload: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(payload))


def counts_by_split(rows: Sequence[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        split = str(row.get("split", "train"))
        counts[split] = counts.get(split, 0) + 1
    return counts
