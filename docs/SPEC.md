# Specification

## Contract

One message, any number of typed questions, one encoder pass for all non-span
questions. The model returns typed answers. It never generates free text.

```python
answer = {
    "choice": {"type": "choice", "probabilities": [...], "pick": 2, "confidence": 0.91},
    "noul": {"type": "noul", "p": 0.97},
    "score": {"type": "score", "probabilities": [...], "pick": 1, "score": 0.42},
    "span": {"type": "span", "tok": [3, 4], "text": "6pm", "p_present": 0.99, "p_span": 0.93},
}
```

## Request limits

Limits come from `meta.json` in the bundle, not from `DecidoraConfig` defaults.
Defaults in code are for toy configs and do not match stage18.

| parameter | stage18 |
|---|---:|
| `state_max` | 384 |
| `question_max` | 192 |
| `option_max` | 32 |
| `span_max` | 32 |
| `max_positions` | 1024 |
| `p_q` | 128 |
| `max_questions` | 64 |

Rules:

- `choice` and `score` require 2-32 options;
- `noul` and `span` reject options;
- state is silently truncated to `state_max - 1` tokens;
- an overlong question raises;
- English only for the four heads.

## Encoding

```text
<state> state... <choice> question... <sep> option... <opt> option... <opt> <ans>
<state> state... <noul> statement... <ans>
<state> state... <score> question... <sep> level... <level> level... <level> <ans>
<state> state... <span> question... <ans>
```

Positions:

- state: `0..state_len-1`;
- question: `p_q + local_position`.

Block ids:

- state: `0`;
- question: `1..N` for multi-question.

Attention mask:

- state sees only state;
- a question sees its own block and all state tokens;
- questions never see each other.

This isolation is why multi-question answers do not depend on order.

## Heads

- `choice`: softmax over option logits, `confidence = 1 - H/log(k)`.
- `score`: softmax over ordered levels, `score = sum(p_i * i/(k-1))`.
- `noul`: `p = sigmoid(logit)`.
- `span`: `tok = [start, end]`, `p_present = 1 - P(null)`,
  `p_span = P(start) * P(end | start)`. Python additionally returns `char`
  offsets.

## Architecture

| parameter | stage18 |
|---|---:|
| parameters | 14 239 236 |
| layers | 12 |
| hidden | 256 |
| attention heads | 4 |
| FF | 1 024 |
| embedding | 128 |
| typed head dim | 128 |
| tokenizer | WordPiece, 30 531 |
| span mode | `span_v2` + `span_null`, non-joint |
| positions | separate for state and question |

`span_joint` is a separate path used by archived stage16b and stage17b. On
stage18 all span questions are batched in one pass.

## Bundle

A bundle is a directory:

```text
meta.json
model.bin
tokenizer.json
temperatures.json        optional
operating_point.json     optional
```

`meta.json` is the contract:

```json
{
  "format": "decidora",
  "version": 1,
  "config": {"state_max": 384, "question_max": 192},
  "bytes": 14614692,
  "tensors": [
    {"name": "word.weight", "shape": [30531, 128], "dtype": "int8", "offset": 0, "scale_offset": 3907968}
  ]
}
```

The reader must use `config` from `meta.json`. Bundle format version is 1.

## Error model

- invalid option count: `ValueError` / `InvalidArgumentException`;
- overlong question: error;
- overlong state: truncated;
- unknown task: error;
- missing bundle file: error with the file name.

Ports must return the same decision and probability within 1e-4. A decision flip
is a failure even if the numeric gap is small.

## Guard

Guard is not a Decidora bundle. It is a float32 vector of hashed character
n-gram weights:

```text
model.bin     float32 little-endian, buckets * 4 bytes
meta.json     buckets, bias, chunking, sha256
calibration.json
policy.json
```

`bucket = FNV-1a64(feature) % buckets`, pooling is the mean of weights over the
features. Chunking is 1536 chars with stride 768. See `docs/GUARD.md`.
