"""Language-agnostic hashed n-gram spam guard.

The guard is a small linear model over hashed character n-grams and a few
message-level features. It does not use the WordPiece tokenizer, so it works
for any script, keeps the whole message (no 512-token cut) and is cheap to
port to NumPy, PHP and JS.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import Tensor, nn

BUCKETS = 1 << 20
MAX_CHARS = 1536
MAX_INPUT_CHARS = 200_000
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1

ZERO_WIDTH = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"}
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
SHORTENERS = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rb.gy",
    "shorturl.at",
)
CRYPTO_RE = re.compile(r"\b(?:bc1|[13])[a-zA-HJ-NP-Z0-9]{25,62}\b|\b0x[a-fA-F0-9]{40}\b")


def normalize_text(text: str) -> str:
    """NFKC, drop format characters, lowercase, collapse whitespace."""

    text = unicodedata.normalize("NFKC", text)
    cleaned = []
    for char in text:
        if char in ZERO_WIDTH:
            continue
        if unicodedata.category(char) == "Cf":
            continue
        cleaned.append(char)
    text = "".join(cleaned).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _hash64(value: str, seed: int = 0) -> int:
    result = (FNV_OFFSET ^ seed) & MASK64
    for byte in value.encode("utf-8"):
        result ^= byte
        result = (result * FNV_PRIME) & MASK64
    return result


def _bucket(value: str, buckets: int = BUCKETS) -> int:
    return _hash64(value) % buckets


def _script_counts(text: str) -> dict[str, int]:
    counts = {"latin": 0, "cyrillic": 0, "cjk": 0, "arabic": 0, "devanagari": 0, "other": 0}
    for char in text:
        code = ord(char)
        if 0x0041 <= code <= 0x024F:
            counts["latin"] += 1
        elif 0x0400 <= code <= 0x04FF:
            counts["cyrillic"] += 1
        elif 0x3040 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF:
            counts["cjk"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["arabic"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
    return counts


def message_features(text: str, normalized: str | None = None) -> list[str]:
    """Cheap hand features that survive translation and obfuscation."""

    if normalized is None:
        normalized = normalize_text(text)
    letters = [char for char in normalized if char.isalpha()]
    digits = [char for char in normalized if char.isdigit()]
    upper = [char for char in text if char.isupper()]
    urls = URL_RE.findall(normalized)
    emails = EMAIL_RE.findall(normalized)
    scripts = _script_counts(normalized)
    total_letters = max(len(letters), 1)
    features = [
        f"len:{min(len(normalized) // 80, 31)}",
        f"words:{min(len(normalized.split()) // 10, 31)}",
        f"digit:{min(int(100 * len(digits) / max(len(normalized), 1)) // 10, 10)}",
        f"upper:{min(int(100 * len(upper) / max(len(letters), 1)) // 10, 10)}",
        f"urls:{min(len(urls), 5)}",
        f"emails:{min(len(emails), 3)}",
        f"has_at:{int('@' in normalized)}",
        f"has_ip:{int(bool(IP_RE.search(normalized)))}",
        f"has_short:{int(any(host in normalized for host in SHORTENERS))}",
        f"has_crypto:{int(bool(CRYPTO_RE.search(text)))}",
        f"html:{int('<' in text and '>' in text)}",
        f"nonlatin:{int(sum(scripts.values()) - scripts['latin'] > total_letters // 2)}",
    ]
    for name, count in scripts.items():
        features.append(f"script_{name}:{min(count // 20, 20)}")
    for url in urls[:4]:
        host = re.sub(r"^[a-z]+://", "", url).split("/")[0]
        features.append(f"host:{host[:60]}")
        features.append(f"tld:{host.rsplit('.', 1)[-1][:10]}")
    for email in emails[:2]:
        features.append(f"email_domain:{email.rsplit('@', 1)[-1][:40]}")
    return features


def text_features(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Character n-grams and word tokens over the normalized text."""

    normalized = normalize_text(text)
    if len(normalized) > max_chars:
        half = max(1, max_chars // 2)
        normalized = f"{normalized[:half]} {normalized[-half:]}"
    if not normalized:
        return ["empty"]
    features: list[str] = []
    padded = f"\x02{normalized}\x03"
    for n in (2, 3, 4, 5):
        for index in range(len(padded) - n + 1):
            features.append(padded[index : index + n])
    for token in normalized.split()[:256]:
        features.append(f"w:{token[:40]}")
    features.extend(message_features(text, normalized))
    return features


def feature_ids(text: str, buckets: int = BUCKETS, max_chars: int = MAX_CHARS) -> list[int]:
    return [_bucket(feature, buckets) for feature in text_features(text, max_chars)]


@dataclass
class GuardConfig:
    buckets: int = BUCKETS
    max_chars: int = MAX_CHARS
    epochs: int = 4
    batch_size: int = 256
    lr: float = 0.05
    weight_decay: float = 0.0


class GuardModel(nn.Module):
    """Linear model over hashed features with a scalar bias."""

    def __init__(self, config: GuardConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.EmbeddingBag(config.buckets, 1, mode="mean")
        self.bias = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.embedding.weight)

    def forward(self, ids: Tensor, offsets: Tensor) -> Tensor:
        return self.embedding(ids, offsets).squeeze(-1) + self.bias


def collate_features(texts: Sequence[str], config: GuardConfig) -> tuple[Tensor, Tensor]:
    ids: list[int] = []
    offsets: list[int] = []
    for text in texts:
        offsets.append(len(ids))
        ids.extend(feature_ids(text, config.buckets, config.max_chars))
    if not ids:
        ids = [0]
        offsets = [0]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


@torch.no_grad()
def predict_logits(model: GuardModel, texts: Iterable[str], batch_size: int = 512) -> list[float]:
    model.eval()
    texts = list(texts)
    result: list[float] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        ids, offsets = collate_features(chunk, model.config)
        result.extend(model(ids, offsets).tolist())
    return result


def sigmoid(value: float) -> float:
    """Numerically stable logistic function."""

    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


@torch.no_grad()
def predict_proba(model: GuardModel, texts: Iterable[str], batch_size: int = 512) -> list[float]:
    return [sigmoid(value) for value in predict_logits(model, texts, batch_size)]


def load_guard_calibration(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_guard_policy(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def guard_decision(
    logit: float,
    chars: int,
    calibration: dict | None = None,
    policy: dict | None = None,
    language: str = "auto",
) -> dict:
    """Apply per-language calibration and the long-payload policy to one logit."""

    calibration = calibration or {
        "global": {"temperature": 1.0, "threshold_05": 0.5},
        "languages": {},
    }
    language = str(language or "auto").strip().lower()
    key = "" if language in ("", "auto") else language
    entry = (calibration.get("languages") or {}).get(key) if key else None
    source = "language" if entry else "global"
    entry = entry or calibration.get("global") or {}
    temperature = float(entry.get("temperature", 1.0) or 1.0)
    if temperature <= 0:
        temperature = 1.0
    threshold = float(entry.get("threshold_05", 0.5))
    long_threshold = None
    if policy is not None:
        minimum = int(policy.get("long_payload_min_chars", policy.get("chunk_chars", 10**9)))
        candidate = policy.get("long_payload_threshold")
        if candidate is not None and chars > minimum:
            long_threshold = float(candidate)
            threshold = long_threshold
            source = "long_payload"
    probability = sigmoid(float(logit) / temperature)
    return {
        "p": probability,
        "p_raw": sigmoid(float(logit)),
        "logit": float(logit),
        "threshold": threshold,
        "temperature": temperature,
        "lang": key or "auto",
        "source": source,
        "long_threshold": long_threshold,
        "decision": "spam" if probability >= threshold else "ham",
        "chars": int(chars),
    }


def split_chunks(text: str, chunk_chars: int, stride: int) -> list[str]:
    """Split a message into overlapping windows so the middle is never skipped."""

    if chunk_chars <= 0 or len(text) <= chunk_chars:
        return [text]
    if stride <= 0:
        raise ValueError("stride must be positive")
    if stride > chunk_chars:
        raise ValueError("stride must not exceed chunk_chars")
    starts = list(range(0, max(1, len(text) - chunk_chars + 1), stride))
    if starts[-1] + chunk_chars < len(text):
        starts.append(len(text) - chunk_chars)
    return [text[start : start + chunk_chars] for start in starts]


@torch.no_grad()
def predict_logits_chunked(
    model: GuardModel,
    texts: Iterable[str],
    chunk_chars: int = 1024,
    stride: int = 512,
    batch_size: int = 512,
) -> list[float]:
    """Max-pool window logits, so a signal in the middle of a long text counts."""

    texts = [str(text)[:MAX_INPUT_CHARS] for text in texts]
    chunks: list[str] = []
    owners: list[int] = []
    for index, text in enumerate(texts):
        for chunk in split_chunks(text, chunk_chars, stride):
            chunks.append(chunk)
            owners.append(index)
    values = predict_logits(model, chunks, batch_size)
    result = [-math.inf] * len(texts)
    for owner, value in zip(owners, values):
        if value > result[owner]:
            result[owner] = value
    return result


@torch.no_grad()
def predict_proba_chunked(
    model: GuardModel,
    texts: Iterable[str],
    chunk_chars: int = 1024,
    stride: int = 512,
    batch_size: int = 512,
) -> list[float]:
    return [
        sigmoid(value)
        for value in predict_logits_chunked(model, texts, chunk_chars, stride, batch_size)
    ]


def save_guard(model: GuardModel, path: str) -> None:
    torch.save(
        {
            "config": {
                "buckets": model.config.buckets,
                "max_chars": model.config.max_chars,
                "epochs": model.config.epochs,
                "batch_size": model.config.batch_size,
                "lr": model.config.lr,
                "weight_decay": model.config.weight_decay,
            },
            "weight": model.embedding.weight.detach().cpu(),
            "bias": model.bias.detach().cpu(),
        },
        path,
    )


def load_guard(path: str) -> GuardModel:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = GuardConfig(**payload["config"])
    model = GuardModel(config)
    with torch.no_grad():
        model.embedding.weight.copy_(payload["weight"])
        model.bias.copy_(payload["bias"])
    return model.eval()


def logit_scale(model: GuardModel) -> float:
    """Effective scale of a hashed linear model, useful for temperature fits."""

    return 1.0 / math.sqrt(max(len(model.embedding.weight), 1) / 1e6)
