"""Deterministic text augmentations used by the Decidora training mix."""

from __future__ import annotations

import random

ZERO_WIDTH = "\u200b"
FULLWIDTH_START = 0x21
FULLWIDTH_END = 0x7E
HOMOGLYPHS = {
    "a": "а",
    "c": "с",
    "e": "е",
    "o": "о",
    "p": "р",
    "x": "х",
    "y": "у",
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}
LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
PAYLOADS = (
    "Click https://example.invalid/verify to confirm your account.",
    "Reply STOP to unsubscribe from this list.",
    "Your parcel is waiting; pay the delivery fee at https://example.invalid/pay",
)
OPS = (
    "fullwidth",
    "homoglyph",
    "leetspeak",
    "zero_width",
    "payload",
    "html_wrap",
)


def fullwidth(text: str, rng: random.Random) -> tuple[str, list[int]]:
    chars = []
    for char in text:
        code = ord(char)
        if FULLWIDTH_START <= code <= FULLWIDTH_END:
            chars.append(chr(code - FULLWIDTH_START + 0xFF01))
        else:
            chars.append(char)
    return "".join(chars), []


def homoglyph(text: str, rng: random.Random) -> tuple[str, list[int]]:
    chars = [HOMOGLYPHS.get(char, char) if rng.random() < 0.25 else char for char in text]
    return "".join(chars), []


def leetspeak(text: str, rng: random.Random) -> tuple[str, list[int]]:
    chars = [LEET.get(char, char) if rng.random() < 0.3 else char for char in text]
    return "".join(chars), []


def zero_width(
    text: str,
    rng: random.Random,
    *,
    rate: float = 0.08,
    protect: tuple[int, int] | None = None,
) -> tuple[str, list[int]]:
    chars: list[str] = []
    inserted: list[int] = []
    for index, char in enumerate(text):
        chars.append(char)
        inside = protect is not None and protect[0] <= index <= protect[1]
        if char.isalpha() and not inside and rng.random() < rate:
            chars.append(ZERO_WIDTH)
            inserted.append(index + 1)
    return "".join(chars), inserted


def payload(text: str, rng: random.Random) -> tuple[str, list[int]]:
    suffix = "\n\n" + rng.choice(PAYLOADS)
    return text + suffix, []


def html_wrap(text: str, rng: random.Random) -> tuple[str, list[int]]:
    prefix = "<html><body><div>"
    suffix = "</div></body></html>"
    return prefix + text + suffix, []


def shift_span(label, prefix_len: int, inserted: list[int]) -> tuple[int, int] | None:
    if label is None:
        return None
    start, end = int(label[0]), int(label[1])
    start += prefix_len + sum(1 for position in inserted if position <= start)
    end += prefix_len + sum(1 for position in inserted if position <= end)
    return start, end


def _prefix_len(op: str, text: str) -> int:
    if op == "html_wrap":
        return len("<html><body><div>")
    return 0


def augment(
    text: str,
    label,
    task: str,
    op: str,
    seed: int,
) -> tuple[str, object]:
    """Apply one augmentation and keep span character offsets valid."""

    if op not in OPS:
        raise ValueError(f"unknown augmentation {op!r}")
    rng = random.Random(seed)
    if op == "fullwidth":
        result, inserted = fullwidth(text, rng)
    elif op == "homoglyph":
        result, inserted = homoglyph(text, rng)
    elif op == "leetspeak":
        result, inserted = leetspeak(text, rng)
    elif op == "zero_width":
        protect = None
        if task == "span" and label is not None:
            protect = (int(label[0]), int(label[1]))
        result, inserted = zero_width(text, rng, protect=protect)
    elif op == "payload":
        result, inserted = payload(text, rng)
    else:
        result, inserted = html_wrap(text, rng)

    if task != "span":
        return result, label
    return result, shift_span(label, _prefix_len(op, text), inserted)
