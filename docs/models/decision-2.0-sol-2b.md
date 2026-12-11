# Decision 2.0 Sol 2B

- **Adapter:** `decision2` — one prompt per question, CandidateHead scoring at option endpoints
- **License:** Apache-2.0
- **Parameters:** ~1.88B · **Architecture:** Qwen3.5-2B + candidate head
- **Language:** English · **Context:** 16,384 tokens

## Default variant

| | |
|---|---|
| Repo | `onnx-community/Decision-2.0-Sol-2B-ONNX` |
| Files | `onnx/model_q4f16.onnx` + `.onnx_data`, `tokenizer.json`, `config.json` |
| Quantization | q4/fp16 |
| Download | 1.05 GB |
| Role | default |

## Variants

| Variant | Quantization | Size | Role | Install |
| --- | --- | ---: | --- | --- |
| `q4f16` * | q4/fp16 | 1.05 GB | default | `dtk models download decision-2.0-sol-2b` |
| `q8` | int8 | 1.72 GB | quality | `dtk models download decision-2.0-sol-2b --variant q8` |

`q4f16` is the size/CPU build. `q8` is the quality build; on the routing fixture
the two differ by at most 0.037 in probability, with the same top choice and
score level. The q8 build has the published parity (max |Δp| 0.017 on 11
questions; 2/30 typed-decisions questions were near-ties).

## Reproducibility

- **Revision:** `5b3478e05ce3ddc63bcffb6c4915c5ad35d8ff18`
- **q4f16 hashes (SHA256):**
  - `onnx/model_q4f16.onnx` — `fa10c540385eb8df0199e6b4a4614a89b6537f7d3ddd90644e7948ae43728d74`
  - `onnx/model_q4f16.onnx_data` — `0b711f5fe3c47ff1bde71b005ce34d1accb1c9c504fbd0e9254bffecc8fad40b`
  - `tokenizer.json` — `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`
  - `config.json` — `27f07619b5cd85b2518a1a2bdbb01c96386584586fda21b7003fbc72ed70f3f1`
- **q8 hashes:** `onnx/model_quantized.onnx`
  `bd5962b894fcba28e0837bf4d0186c47c3ce0b55e74968a626006bda90e00f29`;
  `onnx/model_quantized.onnx_data`
  `11f1e587daf6515d759e9557eebf1c21269c0051bfb13d9432ca017fdad11feb`.
- **Verify:** `dtk models verify decision-2.0-sol-2b`
- **Bench:** `uv run python bench/run.py --suite bench/suites/smoke.jsonl --models decision-2.0-sol-2b`

## Evidence (2026-12-11)

- CPU p50 after warmup on this project's reference i7-13620H: **704 ms** for
  the one-question smoke case (p95 709 ms). The three-question routing fixture
  takes **2,552 ms** q4f16 and **4,795 ms** q8. The model is 2B; it is not a
  millisecond router.
- Routing example (`The order arrived damaged…`): **returns 0.957**, billing
  0.007, technical 0.035; receipt **P(true) 0.959**; urgency **level “Today”
  0.711** (expected score 1.65).
- q4f16 vs q8: max |Δp| **0.0366**, top choice and score level unchanged on
  the fixture.
- The upstream ONNX card reports q8 max |Δp| **0.017** against the packaged
  runtime on 11 questions.

## Contract notes

- Prompt: `Context: … Task type: … Question: … Options:` with one
  `<option>{"description": …, "key": …}</option>` segment per option, then
  `Select the single option… Decision:`.
- Graph inputs: `input_ids`, `attention_mask`, `answer_pos`, `option_pos`;
  output: one logit per option.
- `choice` keeps the option keys; `noul` uses false/true; `score` uses levels
  `0..L-1` and an optional `decision2.score_bias[L]`.
- The prompt is never truncated: an over-budget request is an error.

## Known limitations

- English-evaluated; the base Qwen model is multilingual, but the decision head
  was not evaluated cross-lingually.
- CPU latency is seconds; use it for batch/offline or latency-tolerant routes.
- The model scores the supplied options; it does not explain or generate.
- 16k context is the declared limit; very long inputs are refused, not cut.

## Loading each variant

REST selects the quantization through the standard `model` field using the
alias `decision-2.0-sol-2b@variant`; there is no `variant` field in the request
body.

### `q4f16` (q4/fp16, default)

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("decision-2.0-sol-2b", variant="q4f16")
```

**CLI**

```bash
dtk models download decision-2.0-sol-2b
dtk models use decision-2.0-sol-2b --variant q4f16
dtk decide --model decision-2.0-sol-2b --variant q4f16 \
  --state "..." --q 'route=choice:returns|billing|technical'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "decision-2.0-sol-2b@q4f16", "state": "...",
       "questions": {"route": {"type": "choice",
                     "instructions": "Which team?",
                     "criteria": {"returns": "refunds", "billing": "charges"}}}}'
```

### `q8` (int8, quality)

**Library**

```python
model = DecisionModel("decision-2.0-sol-2b", variant="q8")
```

**CLI**

```bash
dtk models download decision-2.0-sol-2b --variant q8
dtk models use decision-2.0-sol-2b --variant q8
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "decision-2.0-sol-2b@q8", "state": "...",
       "questions": {"urgent": {"type": "noul",
                     "instructions": "Is it urgent?"}}}'
```

## Usage

```bash
dtk models download decision-2.0-sol-2b
dtk decide --model decision-2.0-sol-2b \
  --state "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today." \
  --q 'route=choice:returns=refunds and replacements|billing=payments and invoices|technical=setup and faults' \
  --q 'receipt=noul:Does the customer have a receipt?' \
  --q 'urgency=score:Routine|Soon|Today' --json
```

## Provenance

ONNX conversion by `onnx-community` of `vllm-sr/Decision-2.0-Sol-2B`, the 2B
model of vLLM Semantic Router's Decision 2.0 family. Apache-2.0. The model card
reports 52.1 JevArena and 29.5 on Jev Decision Index 0.2.1.
