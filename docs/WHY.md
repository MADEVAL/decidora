# Why a discriminative model

Most product teams reach for an LLM when they need to route a message, label a
ticket, extract a field or flag spam. That works, but it is the wrong shape for
the job:

- a generative call costs a full decode for an answer that is one token;
- latency is tens to hundreds of milliseconds, sometimes seconds;
- the same input can produce a different label on the next call;
- probabilities are not calibrated, and "confidence" is a story the model tells;
- every new task is a new prompt, a new eval and a new failure mode.

Decidora treats the same problem as a typed classification problem.

## What changes

| property | generative LLM | Decidora |
|---|---|---|
| output | free text, parsed afterwards | typed answer, calibrated |
| latency | one decode per answer | one encoder pass for all non-span questions |
| size | gigabytes | 8.2 MB q4, 14.6 MB int8 |
| hardware | GPU or large CPU budget | CPU, browser, PHP, Rust |
| determinism | sampling dependent | deterministic |
| cost per call | provider dependent | local compute |
| failure mode | hallucinated label | abstain or wrong label, measured |

This is not an argument that small models beat LLMs. It is an argument that one
narrow task should not pay for a general model.

## Where it fits

- triage before an LLM: route, filter, extract, then call the expensive model
  only when needed;
- antispam and abuse checks at the edge, before the message reaches storage;
- form and message understanding with a fixed schema;
- offline and on-prem deployments where a hosted API is not allowed;
- teaching and research: a full encoder, four heads and five runtimes in one
  readable repository.

## Where it does not fit

- open-ended generation, summarization, dialogue;
- languages other than English for `choice`, `score`, `span` (Guard covers
  spam/ham in 22 languages);
- tasks that need world knowledge or multi-step reasoning;
- safety-critical decisions without a second filter and a human path.

## The honest trade

A 14M encoder is cheap, fast and predictable. It is also narrow. Its quality
comes from the data and the calibration, not from scale. On SQuAD 2.0 answerable
questions stage18 reaches EM 0.324 with a text decoder, which is far from an LLM.
On transactional email and SMS it is strong because the task is narrow and the
slices are measured.

Use it where the answer is a label, not a paragraph.
