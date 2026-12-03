"""Model and request configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DecidoraConfig:
    """Shape of the encoder, typed heads and request limits."""

    vocab_size: int = 16_000
    emb_dim: int = 128
    hidden_size: int = 256
    num_layers: int = 12
    num_heads: int = 4
    head_dim: int = 128
    ff_size: int = 768
    max_positions: int = 512
    state_max: int = 128
    question_max: int = 192
    option_max: int = 32
    max_questions: int = 64
    max_sequence: int = 4096
    span_max: int = 16
    span_v2: bool = False
    span_joint: bool = False
    span_null: bool = False
    separate_positions: bool = False
    p_q: int = 128
    dropout: float = 0.0
    ordinal_weight: float = 0.0
    layer_norm_eps: float = 1e-12
    head_norm_eps: float = 1e-5
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.separate_positions:
            if self.state_max > self.max_positions:
                raise ValueError("state_max must fit into max_positions")
            if self.question_max > self.max_positions:
                raise ValueError("question_max must fit into max_positions")
        elif self.p_q + self.question_max > self.max_positions:
            raise ValueError("p_q + question_max must fit into max_positions")
        if self.state_max < 2:
            raise ValueError("state_max must leave room for at least one state token")
        if self.option_max < 2:
            raise ValueError("option_max must be at least 2")
        if self.max_questions < 1:
            raise ValueError("max_questions must be positive")
        if self.max_sequence < 1:
            raise ValueError("max_sequence must be positive")
        if self.span_max < 1:
            raise ValueError("span_max must be positive")
        if self.ordinal_weight < 0:
            raise ValueError("ordinal_weight must be non-negative")

    @property
    def attention_head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def to_dict(self) -> dict:
        return asdict(self)
