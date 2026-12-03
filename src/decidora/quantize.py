"""Compact q4/int8 export format for Decidora checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import DecidoraConfig

BLOCK = 32


def _check_meta(meta: dict, buffer: bytes) -> None:
    if meta.get("format") != "decidora":
        raise ValueError("meta.json: not a Decidora bundle")
    if int(meta.get("version", 0)) != 1:
        raise ValueError(f"meta.json: unsupported bundle version {meta.get('version')!r}")
    expected = meta.get("bytes")
    if expected is not None and int(expected) != len(buffer):
        raise ValueError(
            f"model.bin: {len(buffer)} bytes, meta.json expects {int(expected)}"
        )


def _pad(buffer: bytearray, alignment: int) -> None:
    while len(buffer) % alignment:
        buffer.append(0)


def _bf16_bytes(tensor: torch.Tensor) -> bytes:
    bits = tensor.detach().contiguous().to(torch.bfloat16).view(torch.int16).numpy()
    return bits.view(np.uint16).tobytes()


def quantize_q4(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D tensor to signed 4-bit blocks plus bf16 scales."""

    if tensor.ndim != 2 or tensor.shape[1] % BLOCK:
        raise ValueError("q4 needs a 2D tensor whose last dimension is a multiple of 32")
    rows, cols = tensor.shape
    blocks = cols // BLOCK
    values = tensor.detach().float().reshape(rows, blocks, BLOCK)
    scale = values.abs().amax(dim=-1).clamp_min(1e-8) / 7.0
    quantized = torch.round(values / scale[..., None]).clamp(-8, 7).to(torch.int16) + 8
    low = quantized[..., : BLOCK // 2]
    high = quantized[..., BLOCK // 2 :]
    packed = (low | (high << 4)).to(torch.uint8).contiguous()
    return packed.numpy(), scale.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def dequantize_q4(packed: np.ndarray, scale_bits: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    blocks = cols // BLOCK
    nibbles = np.asarray(packed, dtype=np.uint8).reshape(rows, blocks, BLOCK // 2)
    low = (nibbles & 15).astype(np.int16) - 8
    high = ((nibbles >> 4) & 15).astype(np.int16) - 8
    values = np.concatenate([low, high], axis=2).astype(np.float32)
    scale = (np.asarray(scale_bits, dtype=np.uint32) << 16).view(np.float32)
    return (values * scale.reshape(rows, blocks, 1)).reshape(rows, cols)


def quantize_int8(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    if tensor.ndim != 2:
        raise ValueError("int8 export needs a 2D tensor")
    values = tensor.detach().float()
    scale = values.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    quantized = torch.round(values / scale[:, None]).clamp(-128, 127).to(torch.int8)
    return quantized.numpy(), scale.numpy().astype("<f4")


def dequantize_int8(quantized: np.ndarray, scale: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    return np.asarray(quantized, dtype=np.int8).reshape(rows, cols).astype(np.float32) * np.asarray(
        scale, dtype=np.float32
    ).reshape(rows, 1)


def write_bundle(
    state_dict: dict[str, torch.Tensor],
    config: DecidoraConfig,
    output_dir: str | Path,
    dtype: str = "q4",
) -> dict:
    """Write ``model.bin`` and ``meta.json`` for a model state dict."""

    if dtype not in ("q4", "int8", "f32"):
        raise ValueError("dtype must be q4, int8 or f32")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    buffer = bytearray()
    entries: list[dict] = []

    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu()
        shape = list(tensor.shape)
        entry: dict = {"name": name, "shape": shape}
        if tensor.ndim == 2 and dtype == "q4" and tensor.shape[1] % BLOCK == 0:
            packed, scales = quantize_q4(tensor)
            _pad(buffer, 16)
            offset = len(buffer)
            buffer.extend(packed.tobytes())
            _pad(buffer, 2)
            scale_offset = len(buffer)
            buffer.extend(scales.tobytes())
            entry.update(dtype="q4", offset=offset, scale_offset=scale_offset)
        elif tensor.ndim == 2 and dtype == "int8":
            quantized, scale = quantize_int8(tensor)
            _pad(buffer, 4)
            offset = len(buffer)
            buffer.extend(quantized.tobytes())
            _pad(buffer, 4)
            scale_offset = len(buffer)
            buffer.extend(scale.tobytes())
            entry.update(dtype="int8", offset=offset, scale_offset=scale_offset)
        else:
            values = tensor.float().numpy().astype("<f4")
            _pad(buffer, 4)
            offset = len(buffer)
            buffer.extend(values.tobytes())
            entry.update(dtype="f32", offset=offset)
        entries.append(entry)

    meta = {
        "format": "decidora",
        "version": 1,
        "config": config.to_dict(),
        "bytes": len(buffer),
        "tensors": entries,
    }
    (output / "model.bin").write_bytes(bytes(buffer))
    (output / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
        newline="\n",
    )
    return meta


def load_bundle_model(path: str | Path):
    """Load a bundle into a ready-to-run model."""

    from .model import DecidoraModel

    state, meta = read_bundle(path)
    config = DecidoraConfig(**meta["config"])
    model = DecidoraModel(config)
    model.load_state_dict(state)
    model.eval()
    return model, config, meta


def read_bundle(path: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a bundle back into dequantized float tensors."""

    root = Path(path)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    buffer = (root / "model.bin").read_bytes()
    _check_meta(meta, buffer)
    state: dict[str, torch.Tensor] = {}

    for entry in meta["tensors"]:
        shape = tuple(entry["shape"])
        dtype = entry["dtype"]
        offset = entry["offset"]
        if dtype == "f32":
            count = int(np.prod(shape))
            values = np.frombuffer(buffer, dtype="<f4", count=count, offset=offset).reshape(shape)
            state[entry["name"]] = torch.from_numpy(values.copy())
        elif dtype == "q4":
            rows, cols = shape
            blocks = cols // BLOCK
            packed = np.frombuffer(
                buffer,
                dtype=np.uint8,
                count=rows * blocks * (BLOCK // 2),
                offset=offset,
            )
            scales = np.frombuffer(
                buffer,
                dtype="<u2",
                count=rows * blocks,
                offset=entry["scale_offset"],
            )
            values = dequantize_q4(packed, scales, shape)
            state[entry["name"]] = torch.from_numpy(values.copy())
        elif dtype == "int8":
            rows, cols = shape
            quantized = np.frombuffer(
                buffer,
                dtype=np.int8,
                count=rows * cols,
                offset=offset,
            )
            scales = np.frombuffer(
                buffer,
                dtype="<f4",
                count=rows,
                offset=entry["scale_offset"],
            )
            values = dequantize_int8(quantized, scales, shape)
            state[entry["name"]] = torch.from_numpy(values.copy())
        else:
            raise ValueError(f"unknown tensor dtype {dtype!r}")
    return state, meta
