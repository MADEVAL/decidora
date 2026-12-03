"""Tokenizers used by the request builder.

The production tokenizer is WordPiece. ``CharTokenizer`` is a dependency-free
fallback for tests and smoke runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "<state>",
    "<choice>",
    "<noul>",
    "<score>",
    "<span>",
    "<sep>",
    "<opt>",
    "<level>",
    "<ans>",
]

TYPE_TOKENS = {
    "choice": "<choice>",
    "noul": "<noul>",
    "score": "<score>",
    "span": "<span>",
}


class CharTokenizer:
    """Character-level tokenizer with the same special tokens as WordPiece."""

    def __init__(self, vocab: Sequence[str], lowercase: bool = True) -> None:
        self._vocab = list(vocab)
        self._index = {token: i for i, token in enumerate(self._vocab)}
        self._lowercase = lowercase
        self.pad_id = self._index["[PAD]"]
        self.unk_id = self._index["[UNK]"]

    @classmethod
    def from_texts(cls, texts: Iterable[str], lowercase: bool = True) -> "CharTokenizer":
        chars = set()
        for text in texts:
            if lowercase:
                text = text.lower()
            chars.update(text)
        return cls(SPECIAL_TOKENS + sorted(chars), lowercase=lowercase)

    @classmethod
    def from_file(cls, path: str | Path) -> "CharTokenizer":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("type") != "char":
            raise ValueError("not a character tokenizer file")
        return cls(raw["vocab"], lowercase=bool(raw.get("lowercase", True)))

    def save(self, path: str | Path) -> None:
        payload = {
            "type": "char",
            "lowercase": self._lowercase,
            "vocab": self._vocab,
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
            newline="\n",
        )

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def token_to_id(self, token: str) -> int | None:
        return self._index.get(token)

    def id_to_token(self, token_id: int) -> str:
        return self._vocab[token_id]

    def encode(self, text: str) -> list[int]:
        if self._lowercase:
            text = text.lower()
        return [self._index.get(ch, self.unk_id) for ch in text]

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        if self._lowercase:
            text = text.lower()
        ids = [self._index.get(ch, self.unk_id) for ch in text]
        offsets = [(index, index + 1) for index in range(len(text))]
        return ids, offsets

    def decode(self, ids: Sequence[int]) -> str:
        specials = set(SPECIAL_TOKENS)
        return "".join(
            self._vocab[i] for i in ids if 0 <= i < len(self._vocab) and self._vocab[i] not in specials
        )


class WordPieceTokenizer:
    """Thin wrapper around ``tokenizers`` with a small, explicit API."""

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer
        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.unk_id = tokenizer.token_to_id("[UNK]")
        if self.pad_id is None or self.unk_id is None:
            raise ValueError("tokenizer is missing [PAD] or [UNK]")

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16_000,
        min_frequency: int = 2,
        lowercase: bool = True,
    ) -> "WordPieceTokenizer":
        try:
            from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
        except ImportError as exc:
            raise ImportError(
                "WordPieceTokenizer needs the 'tokenizers' package: pip install tokenizers"
            ) from exc

        tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tokenizer.normalizer = normalizers.BertNormalizer(
            clean_text=True,
            handle_chinese_chars=True,
            strip_accents=True,
            lowercase=lowercase,
        )
        tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tokenizer.decoder = decoders.WordPiece(prefix="##", cleanup=True)
        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def from_vocab_file(
        cls,
        path: str | Path,
        lowercase: bool = True,
        extra_special_tokens: Sequence[str] | None = None,
    ) -> "WordPieceTokenizer":
        """Build a BERT-compatible tokenizer from a plain ``vocab.txt`` file.

        Existing token ids stay untouched, so embeddings from a pretrained
        checkpoint remain aligned. Extra Decidora markers are appended.
        """

        try:
            from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
        except ImportError as exc:
            raise ImportError(
                "WordPieceTokenizer needs the 'tokenizers' package: pip install tokenizers"
            ) from exc

        vocab: dict[str, int] = {}
        for index, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
            token = line.rstrip("\n")
            if token and token not in vocab:
                vocab[token] = len(vocab)
        if "[UNK]" not in vocab:
            raise ValueError("vocab file is missing [UNK]")

        tokenizer = Tokenizer(
            models.WordPiece(vocab=vocab, unk_token="[UNK]", continuing_subword_prefix="##")
        )
        tokenizer.normalizer = normalizers.BertNormalizer(
            clean_text=True,
            handle_chinese_chars=True,
            strip_accents=True,
            lowercase=lowercase,
        )
        tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tokenizer.decoder = decoders.WordPiece(prefix="##", cleanup=True)
        specials = list(dict.fromkeys(SPECIAL_TOKENS + list(extra_special_tokens or [])))
        tokenizer.add_special_tokens(specials)
        return cls(tokenizer)

    @classmethod
    def from_file(cls, path: str | Path) -> "WordPieceTokenizer":
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "WordPieceTokenizer needs the 'tokenizers' package: pip install tokenizers"
            ) from exc
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        self._tokenizer.save(str(path))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    def id_to_token(self, token_id: int) -> str:
        return self._tokenizer.id_to_token(token_id)

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self._tokenizer.encode(text)
        return encoded.ids, list(encoded.offsets)

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=True)


def load_tokenizer(path: str | Path):
    """Load either a character tokenizer or a WordPiece tokenizer."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("type") == "char":
        return CharTokenizer.from_file(path)
    return WordPieceTokenizer.from_file(path)
