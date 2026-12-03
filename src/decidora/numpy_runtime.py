"""Dependency-light NumPy inference for exported Decidora q4/int8 bundles."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import DecidoraConfig

BLOCK = 32


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def read_bundle_numpy(path: str | Path) -> tuple[dict[str, np.ndarray], DecidoraConfig, dict]:
    """Read a bundle without importing torch."""

    root = Path(path)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    buffer = (root / "model.bin").read_bytes()
    if meta.get("format") != "decidora" or int(meta.get("version", 0)) != 1:
        raise ValueError("meta.json: not a supported Decidora bundle")
    if meta.get("bytes") is not None and int(meta["bytes"]) != len(buffer):
        raise ValueError(
            f"model.bin: {len(buffer)} bytes, meta.json expects {int(meta['bytes'])}"
        )
    state: dict[str, np.ndarray] = {}
    for entry in meta["tensors"]:
        shape = tuple(entry["shape"])
        dtype = entry["dtype"]
        offset = entry["offset"]
        if dtype == "f32":
            count = int(np.prod(shape))
            values = np.frombuffer(buffer, dtype="<f4", count=count, offset=offset).reshape(shape)
            state[entry["name"]] = values.astype(np.float32, copy=True)
        elif dtype == "q4":
            rows, cols = shape
            blocks = cols // BLOCK
            packed = np.frombuffer(
                buffer, dtype=np.uint8, count=rows * blocks * (BLOCK // 2), offset=offset
            ).reshape(rows, blocks, BLOCK // 2)
            low = (packed & 15).astype(np.int16) - 8
            high = ((packed >> 4) & 15).astype(np.int16) - 8
            values = np.concatenate([low, high], axis=2).astype(np.float32)
            scales = np.frombuffer(
                buffer, dtype="<u2", count=rows * blocks, offset=entry["scale_offset"]
            ).reshape(rows, blocks)
            state[entry["name"]] = (values * _bf16_to_f32(scales)[..., None]).reshape(shape)
        elif dtype == "int8":
            rows, cols = shape
            values = np.frombuffer(
                buffer, dtype=np.int8, count=rows * cols, offset=offset
            ).reshape(shape)
            scales = np.frombuffer(buffer, dtype="<f4", count=rows, offset=entry["scale_offset"])
            state[entry["name"]] = values.astype(np.float32) * scales[:, None]
        else:
            raise ValueError(f"unknown tensor dtype {dtype!r}")
    return state, DecidoraConfig(**meta["config"]), meta


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    result = x @ weight.T
    if bias is not None:
        result = result + bias
    return result


def _layernorm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + eps) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    # Abramowitz-Stegun 7.1.26 for erf(x / sqrt(2)), max error about 1.5e-7.
    scaled = x * 0.7071067811865476
    absolute = np.abs(scaled)
    t = 1.0 / (1.0 + 0.3275911 * absolute)
    poly = (
        (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t)
        + 0.254829592
    ) * t
    erf = np.sign(scaled) * (1.0 - poly * np.exp(-absolute * absolute))
    return 0.5 * x * (1.0 + erf)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


class NumpyDecidora:
    """Forward pass over dequantized bundle tensors."""

    def __init__(self, state: dict[str, np.ndarray], config: DecidoraConfig) -> None:
        self.state = state
        self.config = config
        self.hidden = config.hidden_size
        self.heads = config.num_heads
        self.attention_head_dim = config.hidden_size // config.num_heads
        self.head_dim = config.head_dim

    def _block_mask(self, block_ids: np.ndarray, joint: bool = False) -> np.ndarray:
        same = block_ids[:, None] == block_ids[None, :]
        query_non_state = block_ids != 0
        key_state = block_ids == 0
        allowed = same | (query_non_state[:, None] & key_state[None, :])
        if joint:
            state = block_ids == 0
            question = block_ids == 1
            allowed = (
                allowed
                | (state[:, None] & question[None, :])
                | (question[:, None] & state[None, :])
            )
        empty = ~allowed.any(axis=-1, keepdims=True)
        return allowed | (empty & np.eye(len(block_ids), dtype=bool))

    def encode(
        self,
        input_ids: Sequence[int],
        position_ids: Sequence[int],
        block_ids: Sequence[int],
        joint: bool = False,
    ) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int64)
        positions = np.asarray(position_ids, dtype=np.int64)
        blocks = np.asarray(block_ids, dtype=np.int64)
        if self.config.separate_positions:
            state_positions = self.state["state_position.weight"][positions]
            question_positions = self.state["question_position.weight"][positions]
            position_embedding = np.where(
                (blocks == 0)[:, None], state_positions, question_positions
            )
        else:
            position_embedding = self.state["position.weight"][positions]
        x = (
            self.state["word.weight"][ids]
            + position_embedding
            + self.state["type0"]
        )
        x = _layernorm(x, self.state["emb_norm.weight"], self.state["emb_norm.bias"], self.config.layer_norm_eps)
        x = _linear(x, self.state["proj.weight"], self.state["proj.bias"])
        mask = self._block_mask(blocks, joint=joint)

        for index in range(self.config.num_layers):
            prefix = f"blocks.{index}."
            q = _linear(x, self.state[prefix + "q.weight"], self.state[prefix + "q.bias"])
            k = _linear(x, self.state[prefix + "k.weight"], self.state[prefix + "k.bias"])
            v = _linear(x, self.state[prefix + "v.weight"], self.state[prefix + "v.bias"])
            length = x.shape[0]
            q = q.reshape(length, self.heads, self.attention_head_dim).transpose(1, 0, 2)
            k = k.reshape(length, self.heads, self.attention_head_dim).transpose(1, 0, 2)
            v = v.reshape(length, self.heads, self.attention_head_dim).transpose(1, 0, 2)
            scores = q @ k.transpose(0, 2, 1) / math.sqrt(self.attention_head_dim)
            scores = np.where(mask[None, :, :], scores, -1e9)
            attention = _softmax(scores, axis=-1)
            context = (attention @ v).transpose(1, 0, 2).reshape(length, self.hidden)
            x = _layernorm(
                x + _linear(context, self.state[prefix + "o.weight"], self.state[prefix + "o.bias"]),
                self.state[prefix + "ln1.weight"],
                self.state[prefix + "ln1.bias"],
                self.config.layer_norm_eps,
            )
            feed = _gelu(
                _linear(x, self.state[prefix + "fc.weight"], self.state[prefix + "fc.bias"])
            )
            x = _layernorm(
                x + _linear(feed, self.state[prefix + "fc2.weight"], self.state[prefix + "fc2.bias"]),
                self.state[prefix + "ln2.weight"],
                self.state[prefix + "ln2.bias"],
                self.config.layer_norm_eps,
            )
        return _layernorm(
            x,
            self.state["head_norm.weight"],
            self.state["head_norm.bias"],
            self.config.head_norm_eps,
        )

    def predict(
        self,
        hidden: np.ndarray,
        encoded: Any,
        temperature: float = 1.0,
    ) -> dict:
        answer = hidden[encoded.answer_index]
        if encoded.task in ("choice", "score"):
            prefix = "choice." if encoded.task == "choice" else "score."
            query = answer @ self.state[prefix + "question.weight"].T
            options = hidden[np.asarray(encoded.option_indices, dtype=np.int64)]
            options = options @ self.state[prefix + "option.weight"].T
            logits = (
                math.exp(float(self.state[prefix + "scale"]))
                * (query @ options.T)
                / math.sqrt(self.head_dim)
            )
            probabilities = _softmax(logits / temperature)
            entropy = -(probabilities * np.log(np.clip(probabilities, 1e-12, None))).sum()
            result = {
                "type": encoded.task,
                "probabilities": probabilities.tolist(),
                "pick": int(probabilities.argmax()),
                "confidence": float(1 - entropy / math.log(len(probabilities))),
            }
            if encoded.task == "score" and len(probabilities) > 1:
                result["score"] = float(
                    (probabilities * np.arange(len(probabilities)) / (len(probabilities) - 1)).sum()
                )
            return result

        if encoded.task == "noul":
            logit = float(
                answer @ self.state["noul.proj.weight"].reshape(-1)[: self.hidden]
                + self.state["noul.proj.bias"][0]
            )
            return {"type": "noul", "p": float(1 / (1 + math.exp(-logit / temperature)))}

        state_indices = np.asarray(encoded.state_indices, dtype=np.int64)
        if len(state_indices) == 0:
            return {
                "type": "span",
                "tok": [0, -1],
                "text": "",
                "p_present": 0.0,
                "p_span": 0.0,
                "_state_ids": encoded.state_ids,
            }
        h_state = hidden[state_indices]
        if self.config.span_v2:
            cross_query = _linear(h_state, self.state["span.cross_query.weight"])
            cross_key = _linear(hidden, self.state["span.cross_key.weight"])
            cross_value = _linear(hidden, self.state["span.cross_value.weight"])
            question_mask = np.asarray(encoded.block_ids) != 0
            scores = cross_query @ cross_key.T / math.sqrt(self.hidden)
            scores = np.where(question_mask[None, :], scores, -1e9)
            attention = _softmax(scores, axis=-1)
            context = attention @ cross_value
            h_state = _layernorm(
                h_state + _linear(context, self.state["span.cross_out.weight"]),
                self.state["span.cross_norm.weight"],
                self.state["span.cross_norm.bias"],
                self.config.layer_norm_eps,
            )
        query = answer @ self.state["span.start_question.weight"].T
        keys = h_state @ self.state["span.start_key.weight"].T
        start_logits = np.concatenate(
            [
                [float(answer @ self.state["span.start_null.weight"].reshape(-1)[: self.hidden]
                       + self.state["span.start_null.bias"][0])],
                (keys @ query) / math.sqrt(self.head_dim),
            ]
        )
        start_probs = _softmax(start_logits / temperature)
        start = int(np.argmax(start_logits[1:]))
        if (self.config.span_joint or self.config.span_null) and start_logits[0] >= np.max(
            start_logits[1:]
        ):
            start = -1
        if start < 0:
            return {
                "type": "span",
                "tok": [0, -1],
                "text": "",
                "p_present": float(1 - start_probs[0]),
                "p_span": 0.0,
                "_state_ids": encoded.state_ids,
            }

        positions = np.arange(len(state_indices))
        valid = (positions >= start) & (positions < start + self.config.span_max)
        end_query = (
            answer @ self.state["span.end_question.weight"].T
            + h_state[start] @ self.state["span.end_start.weight"].T
        )
        end_logits = (h_state @ self.state["span.end_key.weight"].T) @ end_query / math.sqrt(
            self.head_dim
        )
        end_logits = np.where(valid, end_logits, -1e9)
        end_probs = _softmax(end_logits / temperature)
        end = int(np.argmax(end_logits))
        return {
            "type": "span",
            "tok": [start, end],
            "text": "",
            "p_present": float(1 - start_probs[0]),
            "p_span": float(np.exp(np.log(start_probs[1 + start]) + np.log(end_probs[end]))),
            "_start_probs": start_probs,
            "_state_ids": encoded.state_ids,
        }


def predict_numpy(model: NumpyDecidora, encoder: Any, example, temperature: float = 1.0) -> dict:
    encoded = encoder.encode(example)
    joint = bool(model.config.span_joint and example.task == "span")
    hidden = model.encode(
        encoded.input_ids, encoded.position_ids, encoded.block_ids, joint=joint
    )
    result = model.predict(hidden, encoded, temperature=temperature)
    if result["type"] == "span":
        start, end = result["tok"]
        result["text"] = encoder.tokenizer.decode(result.pop("_state_ids")[start : end + 1])
        result.pop("_start_probs", None)
    return result
