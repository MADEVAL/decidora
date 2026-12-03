# Formats

## Request

```text
<state> state... <choice> question... <sep> option... <opt> option... <opt> <ans>
<state> state... <noul> statement... <ans>
<state> state... <score> question... <sep> level... <level> level... <level> <ans>
<state> state... <span> question... <ans>
```

Special tokens:

```text
[PAD] [UNK] [CLS] [SEP] [MASK]
<state> <choice> <noul> <score> <span> <sep> <opt> <level> <ans>
```

Positions: state at `0..state_len-1`, question at `p_q + local_position`.
Block ids: state `0`, questions `1..N`. A question sees the state and itself,
never another question.

## Answer shapes

| head | fields |
|---|---|
| `choice` | `probabilities`, `pick`, `confidence` |
| `noul` | `p` |
| `score` | `probabilities`, `pick`, `score` |
| `span` | `tok`, `text`, `p_present`, `p_span`; `char` in Python |

`confidence = 1 - H/log(k)`. `score = sum(p_i * i/(k-1))`.
`p_span = P(start) * P(end | start)`.

PHP and JavaScript return `tok` and decoded text. Python also returns character
offsets from the tokenizer.

## Bundle

```text
model.bin
meta.json
```

`meta.json`:

```json
{
  "format": "decidora",
  "version": 1,
  "config": {"vocab_size": 16000, "hidden_size": 256},
  "bytes": 123456,
  "tensors": [
    {"name": "word.weight", "shape": [16000, 128], "dtype": "q4", "offset": 0, "scale_offset": 2048000}
  ]
}
```

Optional files next to the bundle:

- `tokenizer.json`;
- `temperatures.json`, e.g. `{"choice": 1.2, "noul": 0.76, "score": 1.08, "span": 1.14}`;
- `operating_point.json` with `threshold`, `noul.abstain_margin`, `families`;
- domain variants copied from the release: `temperatures_*.json`,
  `operating_point_*.json`.

`config` may contain `ordinal_weight`. Ports ignore it, it only affects the
training loss.

## Tensor storage

`model.bin` is a flat set of tensors described by `meta.json`.

| dtype | layout |
|---|---|
| `f32` | little-endian float32 |
| `q4` | 16 nibbles plus a bf16 scale per 32 weights |
| `int8` | int8 per weight plus one float32 scale per row |

Q4 details:

- block of 32 weights;
- values `-8..7`;
- 16 bytes per block: first 16 values in low nibbles, second 16 in high nibbles;
- one bf16 scale per block.

Alignment:

- q4: `offset` multiple of 16, `scale_offset` multiple of 2;
- int8: `offset` multiple of 4, `scale_offset` multiple of 4;
- f32: `offset` multiple of 4.

## Few-shot corrections

`make_protos` builds one prototype per option:

- `vectors`: mean vector per option;
- `counts`: number of examples;
- `center`: mean of all examples, or an explicit center;
- `lam`: strength, fitted with leave-one-out when base logits are supplied.

`apply_proto_logits` adds:

```text
lam * beta[bucket(count)] * cos(query - center, prototype - center)
```

to `choice` and `score` logits. Model weights do not change.

## Guard web bundle

Guard uses its own format:

```text
guard/model.bin     float32-le, exactly buckets * 4 bytes
guard/meta.json
guard/calibration.json
guard/policy.json
```

`meta.json`:

```json
{
  "format": "decidora-guard",
  "format_version": 1,
  "dtype": "float32",
  "byte_order": "little",
  "buckets": 2097152,
  "max_chars": 1536,
  "chunk_chars": 1536,
  "chunk_stride": 768,
  "bias": 0.8949388265609741,
  "parameters": 2097153,
  "model_bin_bytes": 8388608,
  "model_bin_sha256": "..."
}
```

`model.bin` is the weight vector with no header. Bias is in `meta.json`.
`bucket = FNV-1a64(feature) % buckets`, pooling is the mean over all features.
Chunking and calibration are described in `docs/GUARD.md`.
