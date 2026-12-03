"""Single-example and multi-question inference helpers."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from .corrections import apply_proto_logits
from .data import Example, RequestEncoder, collate
from .model import ChoiceHead, DecidoraModel


def _temperature(temperatures: dict[str, float] | None, task: str) -> float:
    if not temperatures:
        return 1.0
    value = float(temperatures.get(task, 1.0))
    if value <= 0:
        raise ValueError(f"temperature for {task!r} must be positive")
    return value


def _choice_result(
    logits: torch.Tensor,
    task: str,
    temperature: float,
    qvec: torch.Tensor,
) -> dict:
    probs = F.softmax(logits / temperature, dim=-1)
    k = probs.numel()
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum()
    result = {
        "type": task,
        "probabilities": probs.tolist(),
        "pick": int(probs.argmax()),
        "confidence": float(1 - entropy / math.log(k)) if k > 1 else 1.0,
        "qvec": qvec.tolist(),
    }
    if task == "score" and k > 1:
        index = torch.arange(k, device=probs.device, dtype=probs.dtype)
        result["score"] = float((probs * index / (k - 1)).sum())
    return result


def _noul_result(logit: torch.Tensor, temperature: float) -> dict:
    return {"type": "noul", "p": float(torch.sigmoid(logit / temperature))}


def _span_result(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    predicted: torch.Tensor,
    state_ids: Sequence[int],
    tokenizer,
    temperature: float,
    offsets: Sequence[tuple[int, int]] | None = None,
    null_prob_threshold: float | None = None,
) -> dict:
    state_len = len(state_ids)
    if state_len == 0:
        return {
            "type": "span",
            "tok": [0, -1],
            "char": [0, -1],
            "text": "",
            "p_present": 0.0,
            "p_span": 0.0,
        }

    scaled_start = start_logits / temperature
    scaled_end = end_logits / temperature
    start_probs = F.softmax(scaled_start, dim=-1)
    present_probability = float(1 - start_probs[0])
    start = int(predicted[0])
    if start < 0 or (
        null_prob_threshold is not None and present_probability <= null_prob_threshold
    ):
        return {
            "type": "span",
            "tok": [0, -1],
            "char": [0, -1],
            "text": "",
            "p_present": present_probability,
            "p_span": 0.0,
        }
    end = int(scaled_end.argmax())
    start_logp = F.log_softmax(scaled_start, dim=-1)[1 + start]
    end_logp = F.log_softmax(scaled_end, dim=-1)[end]
    text = tokenizer.decode(state_ids[start : end + 1])
    if offsets and start < len(offsets) and end < len(offsets):
        char = [int(offsets[start][0]), int(offsets[end][1]) - 1]
    else:
        char = [0, -1]
    return {
        "type": "span",
        "tok": [start, end],
        "char": char,
        "text": text,
        "p_present": float(1 - start_probs[0]),
        "p_span": float(torch.exp(start_logp + end_logp)),
    }


def _apply_proto(
    logits: torch.Tensor,
    query: torch.Tensor,
    protos: dict | None,
    beta: Sequence[float] | None,
) -> torch.Tensor:
    if protos is None:
        return logits
    if beta is None:
        raise ValueError("protos need beta coefficients")
    adjusted = apply_proto_logits(
        logits.detach().cpu().tolist(),
        query.detach().cpu().tolist(),
        protos,
        beta,
    )
    return torch.as_tensor(adjusted, dtype=torch.float32, device=logits.device)


@torch.no_grad()
def predict(
    model: DecidoraModel,
    encoder: RequestEncoder,
    example: Example,
    device: torch.device | str | None = None,
    protos: dict | None = None,
    beta: Sequence[float] | None = None,
    temperatures: dict[str, float] | None = None,
    null_threshold: float = 0.0,
    null_prob_threshold: float | None = None,
) -> dict:
    """Return typed probabilities for one example.

    ``choice`` and ``score`` return ``probabilities``, ``pick`` and
    ``confidence``. ``noul`` returns ``p``. ``span`` returns ``tok``,
    ``text``, ``p_present`` and ``p_span``.
    """

    if device is None:
        device = next(model.parameters()).device
    encoded = encoder.encode(example)
    batch = collate([encoded], require_labels=False).to(device)
    temperature = _temperature(temperatures, example.task)

    was_training = model.training
    model.eval()
    try:
        if example.task in ("choice", "score"):
            head = model.choice if example.task == "choice" else model.score
            logits, qvec = model._choice_logits(batch, head)
            logits = _apply_proto(logits[0], qvec[0], protos, beta)
            return _choice_result(logits, example.task, temperature, qvec[0])

        if example.task == "noul":
            if protos is None:
                logit = model.forward_noul(batch)[0]
            else:
                _, h_answer = model.encode_answer(batch)
                logit = model.noul(h_answer)[0]
                pair = _apply_proto(
                    torch.stack([torch.zeros_like(logit), logit]),
                    h_answer[0],
                    protos,
                    beta,
                )
                logit = pair[1] - pair[0]
            return _noul_result(logit, temperature)

        start_logits, end_logits, predicted = model.forward_span(
            batch, null_threshold=null_threshold
        )
        return _span_result(
            start_logits[0],
            end_logits[0],
            predicted,
            encoded.state_ids,
            encoder.tokenizer,
            temperature,
            encoded.state_offsets,
            null_prob_threshold=null_prob_threshold,
        )
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def answer(
    model: DecidoraModel,
    encoder: RequestEncoder,
    state: str,
    questions: Sequence[Example],
    device: torch.device | str | None = None,
    protos: Sequence[dict | None] | None = None,
    beta: Sequence[float] | None = None,
    temperatures: dict[str, float] | None = None,
    null_threshold: float = 0.0,
    null_prob_threshold: float | None = None,
) -> list[dict]:
    """Answer several isolated questions about one state in a single pass.

    Answers must match :func:`predict` for each question. ``protos`` holds one
    optional prototype dictionary per question.
    """

    if device is None:
        device = next(model.parameters()).device
    encoded = encoder.encode_multi(state, questions)
    input_ids = torch.tensor([encoded.input_ids], device=device)
    position_ids = torch.tensor([encoded.position_ids], device=device)
    block_ids = torch.tensor([encoded.block_ids], device=device)
    attention_mask = torch.tensor([encoded.attention_mask], device=device)

    was_training = model.training
    model.eval()
    try:
        hidden = model.encode(input_ids, position_ids, block_ids, attention_mask)
        hq = model.head_norm(hidden)[0]
        state_index = torch.tensor(encoded.state_indices, device=device, dtype=torch.long)
        h_state = hq[state_index]
        state_mask = torch.ones(1, len(encoded.state_indices), dtype=torch.bool, device=device)

        results: list[dict] = []
        for index, slot in enumerate(encoded.questions):
            h_answer = hq[slot.answer_index]
            question_protos = protos[index] if protos is not None else None
            temperature = _temperature(temperatures, slot.task)

            if model.config.span_joint and slot.task == "span":
                results.append(
                    predict(
                        model,
                        encoder,
                        questions[index],
                        device=device,
                        protos=question_protos,
                        temperatures=temperatures,
                        null_threshold=null_threshold,
                        null_prob_threshold=null_prob_threshold,
                    )
                )
                continue

            if slot.task in ("choice", "score"):
                head: ChoiceHead = model.choice if slot.task == "choice" else model.score
                option_index = torch.tensor(slot.option_indices, device=device, dtype=torch.long)
                logits = head(h_answer[None], hq[option_index][None])[0]
                qvec = head.question(h_answer[None])[0]
                logits = _apply_proto(logits, qvec, question_protos, beta)
                results.append(_choice_result(logits, slot.task, temperature, qvec))
            elif slot.task == "noul":
                logit = model.noul(h_answer[None])[0]
                if question_protos is not None:
                    pair = _apply_proto(
                        torch.stack([torch.zeros_like(logit), logit]),
                        h_answer,
                        question_protos,
                        beta,
                    )
                    logit = pair[1] - pair[0]
                results.append(_noul_result(logit, temperature))
            else:
                question_mask = block_ids.eq(index + 1) & attention_mask.bool()
                start_logits, end_logits, predicted = model.span(
                    h_answer[None],
                    h_state[None],
                    state_mask,
                    question_hidden=hq[None],
                    question_mask=question_mask,
                    allow_null=model.config.span_joint or model.config.span_null,
                    null_threshold=null_threshold,
                )
                results.append(
                    _span_result(
                        start_logits[0],
                        end_logits[0],
                        predicted,
                        encoded.state_ids,
                        encoder.tokenizer,
                        temperature,
                        encoded.state_offsets,
                        null_prob_threshold=null_prob_threshold,
                    )
                )
        return results
    finally:
        if was_training:
            model.train()
