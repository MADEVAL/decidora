"""PyTorch implementation of the Decidora encoder and typed heads."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import DecidoraConfig
from .data import Batch


class EncoderBlock(nn.Module):
    """Post-LN transformer block with explicit block-aware attention."""

    def __init__(self, config: DecidoraConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.attention_head_dim
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.o = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden, eps=config.layer_norm_eps)
        self.fc = nn.Linear(hidden, config.ff_size)
        self.fc2 = nn.Linear(config.ff_size, hidden)
        self.ln2 = nn.LayerNorm(hidden, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        batch, length, hidden = x.shape
        q = self.q(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask[:, None, :, :], -1e9)
        attention = F.softmax(scores, dim=-1)
        context = (attention @ v).transpose(1, 2).reshape(batch, length, hidden)
        x = self.ln1(x + self.dropout(self.o(context)))

        ff = self.fc2(F.gelu(self.fc(x)))
        return self.ln2(x + self.dropout(ff))


class ChoiceHead(nn.Module):
    """Score options by a dot product against a question vector."""

    def __init__(self, hidden: int, head_dim: int) -> None:
        super().__init__()
        self.question = nn.Linear(hidden, head_dim, bias=False)
        self.option = nn.Linear(hidden, head_dim, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, h_answer: Tensor, h_options: Tensor) -> Tensor:
        q = self.question(h_answer)
        o = self.option(h_options)
        logits = torch.exp(self.scale) * (q[:, None, :] * o).sum(-1) / math.sqrt(q.shape[-1])
        return logits


class NoulHead(nn.Module):
    """Predict the probability that a statement is true."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, 1)

    def forward(self, h_answer: Tensor) -> Tensor:
        return self.proj(h_answer).squeeze(-1)


class SpanHead(nn.Module):
    """Predict start and end pointers over state tokens, with a null start.

    ``span_v2`` adds a single cross-attention layer that conditions state
    tokens on the question. Without it the state representation never sees the
    question, so the pointer degenerates into a static token/query dot product.
    """

    def __init__(
        self,
        hidden: int,
        head_dim: int,
        span_max: int,
        span_v2: bool = False,
        layer_norm_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.span_max = span_max
        self.span_v2 = span_v2
        self.start_question = nn.Linear(hidden, head_dim, bias=False)
        self.start_key = nn.Linear(hidden, head_dim, bias=False)
        self.start_null = nn.Linear(hidden, 1)
        self.end_question = nn.Linear(hidden, head_dim, bias=False)
        self.end_start = nn.Linear(hidden, head_dim, bias=False)
        self.end_key = nn.Linear(hidden, head_dim, bias=False)
        self.scale = math.sqrt(head_dim)
        if span_v2:
            self.cross_query = nn.Linear(hidden, hidden, bias=False)
            self.cross_key = nn.Linear(hidden, hidden, bias=False)
            self.cross_value = nn.Linear(hidden, hidden, bias=False)
            self.cross_out = nn.Linear(hidden, hidden, bias=False)
            self.cross_norm = nn.LayerNorm(hidden, eps=layer_norm_eps)
            self.cross_scale = 1.0 / math.sqrt(hidden)

    def condition(
        self,
        h_state: Tensor,
        question_hidden: Tensor | None,
        question_mask: Tensor | None,
    ) -> Tensor:
        """Let each state token attend to the question before pointing."""

        if not self.span_v2 or question_hidden is None:
            return h_state
        query = self.cross_query(h_state)
        key = self.cross_key(question_hidden)
        value = self.cross_value(question_hidden)
        scores = torch.einsum("bth,bsh->bts", query, key) * self.cross_scale
        if question_mask is not None:
            scores = scores.masked_fill(~question_mask.bool()[:, None, :], -1e9)
        attention = F.softmax(scores, dim=-1)
        context = torch.einsum("bts,bsh->bth", attention, value)
        return self.cross_norm(h_state + self.cross_out(context))

    def forward(
        self,
        h_answer: Tensor,
        h_state: Tensor,
        state_mask: Tensor,
        start_index: Tensor | None = None,
        question_hidden: Tensor | None = None,
        question_mask: Tensor | None = None,
        allow_null: bool = False,
        null_threshold: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch, state_len, _ = h_state.shape
        device = h_state.device
        h_state = self.condition(h_state, question_hidden, question_mask)

        q = self.start_question(h_answer)[:, None, :]
        k = self.start_key(h_state)
        start = (q * k).sum(-1) / self.scale
        if state_len:
            start = start.masked_fill(~state_mask.bool(), -1e9)
        null = self.start_null(h_answer)
        start_logits = torch.cat([null, start], dim=1)

        if start_index is None:
            if state_len:
                predicted = start_logits[:, 1:].argmax(dim=-1)
                if allow_null:
                    null_logit = start_logits[:, 0]
                    best_logit = start_logits[:, 1:].max(dim=-1).values
                    predicted = torch.where(
                        null_logit >= best_logit + null_threshold,
                        torch.full_like(predicted, -1),
                        predicted,
                    )
            else:
                predicted = torch.zeros(batch, dtype=torch.long, device=device)
        else:
            predicted = start_index

        if state_len:
            positions = torch.arange(state_len, device=device)[None, :]
            has_start = predicted >= 0
            safe_start = predicted.clamp(min=0)
            valid = (
                (positions >= safe_start[:, None])
                & (positions < safe_start[:, None] + self.span_max)
                & state_mask.bool()
                & has_start[:, None]
            )
            h_start = h_state[torch.arange(batch, device=device), safe_start]
        else:
            valid = torch.zeros(batch, 0, dtype=torch.bool, device=device)
            h_start = torch.zeros(batch, h_state.shape[-1], device=device)

        end_query = self.end_question(h_answer) + self.end_start(h_start)
        end_logits = (self.end_key(h_state) * end_query[:, None, :]).sum(-1) / self.scale
        if state_len:
            end_logits = end_logits.masked_fill(~valid, -1e9)
        return start_logits, end_logits, predicted


class DecidoraModel(nn.Module):
    """Small encoder with four typed decision heads."""

    def __init__(self, config: DecidoraConfig) -> None:
        super().__init__()
        self.config = config
        self.word = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=config.pad_token_id)
        if config.separate_positions:
            self.state_position = nn.Embedding(config.max_positions, config.emb_dim)
            self.question_position = nn.Embedding(config.max_positions, config.emb_dim)
        else:
            self.position = nn.Embedding(config.max_positions, config.emb_dim)
        self.type0 = nn.Parameter(torch.zeros(config.emb_dim))
        self.emb_norm = nn.LayerNorm(config.emb_dim, eps=config.layer_norm_eps)
        self.proj = nn.Linear(config.emb_dim, config.hidden_size)
        self.blocks = nn.ModuleList([EncoderBlock(config) for _ in range(config.num_layers)])
        self.head_norm = nn.LayerNorm(config.hidden_size, eps=config.head_norm_eps)
        self.choice = ChoiceHead(config.hidden_size, config.head_dim)
        self.score = ChoiceHead(config.hidden_size, config.head_dim)
        self.noul = NoulHead(config.hidden_size)
        self.span = SpanHead(
            config.hidden_size,
            config.head_dim,
            config.span_max,
            span_v2=config.span_v2,
            layer_norm_eps=config.layer_norm_eps,
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def attention_mask(self, block_ids: Tensor, attention_mask: Tensor, joint: bool = False) -> Tensor:
        """Boolean [B, T, T] mask: same block plus state for non-state queries.

        ``joint`` additionally lets state and the first question block attend to
        each other, which is required for span QA.
        """

        same = block_ids[:, :, None].eq(block_ids[:, None, :])
        query_non_state = block_ids.ne(0)[:, :, None]
        key_state = block_ids.eq(0)[:, None, :]
        allowed = same | (query_non_state & key_state)
        if joint:
            state = block_ids.eq(0)
            question = block_ids.eq(1)
            allowed = (
                allowed
                | (state[:, :, None] & question[:, None, :])
                | (question[:, :, None] & state[:, None, :])
            )
        allowed = allowed & attention_mask[:, None, :].bool()
        eye = torch.eye(block_ids.shape[1], dtype=torch.bool, device=block_ids.device)[None, :, :]
        empty = ~allowed.any(dim=-1, keepdim=True)
        return allowed | (empty & eye)

    def encode(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        block_ids: Tensor,
        attention_mask: Tensor,
        joint: bool = False,
    ) -> Tensor:
        mask = self.attention_mask(block_ids, attention_mask, joint=joint)
        if self.config.separate_positions:
            state_pos = self.state_position(position_ids)
            question_pos = self.question_position(position_ids)
            positions = torch.where(block_ids.eq(0)[..., None], state_pos, question_pos)
        else:
            positions = self.position(position_ids)
        x = self.word(input_ids) + positions + self.type0
        x = self.emb_norm(x)
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, mask)
        return x

    @staticmethod
    def _gather_rows(hidden: Tensor, index: Tensor) -> Tensor:
        batch = hidden.shape[0]
        return hidden[torch.arange(batch, device=hidden.device), index]

    def encode_answer(self, batch: Batch, joint: bool = False) -> tuple[Tensor, Tensor]:
        """Encode a batch and return normalized hidden states plus answer rows."""

        hidden = self.encode(
            batch.input_ids,
            batch.position_ids,
            batch.block_ids,
            batch.attention_mask,
            joint=joint,
        )
        hq = self.head_norm(hidden)
        return hq, self._gather_rows(hq, batch.answer_index)

    def _choice_logits(self, batch: Batch, head: ChoiceHead) -> tuple[Tensor, Tensor]:
        hq, h_answer = self.encode_answer(batch)
        batch_index = torch.arange(hq.shape[0], device=hq.device)[:, None]
        h_options = hq[batch_index, batch.option_indices]
        logits = head(h_answer, h_options).masked_fill(~batch.option_mask.bool(), -1e9)
        return logits, head.question(h_answer)

    def forward_choice(self, batch: Batch) -> Tensor:
        return self._choice_logits(batch, self.choice)[0]

    def forward_score(self, batch: Batch) -> Tensor:
        return self._choice_logits(batch, self.score)[0]

    def forward_noul(self, batch: Batch) -> Tensor:
        _, h_answer = self.encode_answer(batch)
        return self.noul(h_answer)

    def forward_span(
        self,
        batch: Batch,
        start_index: Tensor | None = None,
        allow_null: bool | None = None,
        null_threshold: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if allow_null is None:
            allow_null = self.config.span_joint or self.config.span_null
        hq, h_answer = self.encode_answer(batch, joint=self.config.span_joint)
        batch_index = torch.arange(hq.shape[0], device=hq.device)[:, None]
        h_state = hq[batch_index, batch.state_indices]
        question_hidden = None
        question_mask = None
        if self.config.span_v2:
            question_hidden = hq
            question_mask = batch.block_ids.ne(0) & batch.attention_mask.bool()
        return self.span(
            h_answer,
            h_state,
            batch.state_mask.bool(),
            start_index=start_index,
            question_hidden=question_hidden,
            question_mask=question_mask,
            allow_null=allow_null,
            null_threshold=null_threshold,
        )

    def compute_loss(self, batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        if batch.task in ("choice", "score"):
            logits = self.forward_choice(batch) if batch.task == "choice" else self.forward_score(batch)
            hard = F.cross_entropy(logits, batch.class_labels, reduction="none")
            if batch.soft_label_mask.any():
                log_probabilities = F.log_softmax(logits, dim=-1)
                soft = -(batch.soft_labels * log_probabilities).sum(dim=-1)
                loss = torch.where(batch.soft_label_mask.bool(), soft, hard).mean()
            else:
                loss = hard.mean()
            terms = {"loss": loss.detach(), "logits": logits.detach()}
            if batch.task == "score" and self.config.ordinal_weight > 0:
                probabilities = F.softmax(logits, dim=-1)
                levels = torch.arange(logits.shape[-1], device=logits.device, dtype=probabilities.dtype)
                expected = (probabilities * levels).sum(dim=-1)
                span = (batch.option_mask.sum(dim=-1) - 1).clamp(min=1).to(probabilities.dtype)
                ordinal = ((expected - batch.class_labels.float()).abs() / span).mean()
                loss = loss + self.config.ordinal_weight * ordinal
                terms["ordinal"] = ordinal.detach()
            return loss, terms

        if batch.task == "noul":
            logits = self.forward_noul(batch)
            loss = F.binary_cross_entropy_with_logits(logits, batch.noul_labels)
            return loss, {"loss": loss.detach(), "logits": logits.detach()}

        gold_start = (batch.span_starts - 1).clamp(min=0)
        start_logits, end_logits, _ = self.forward_span(batch, start_index=gold_start)
        start_loss = F.cross_entropy(start_logits, batch.span_starts)
        if (batch.span_ends >= 0).any():
            end_loss = F.cross_entropy(end_logits, batch.span_ends, ignore_index=-100)
        else:
            end_loss = start_loss.new_zeros(())
        loss = start_loss + end_loss
        return loss, {
            "loss": loss.detach(),
            "start_loss": start_loss.detach(),
            "end_loss": end_loss.detach(),
        }

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
