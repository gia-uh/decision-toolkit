# Decision 2.0 Eos 0.8B

- **Adapter:** `decision2` — one prompt per question, CandidateHead scoring at option endpoints
- **License:** Apache-2.0
- **Parameters:** ~0.75B · **Architecture:** Qwen3.5-0.8B + candidate head
- **Language:** English-evaluated · **Context:** 16,384 tokens

## Default variant

| | |
|---|---|
| Repo | `onnx-community/Decision-2.0-Eos-0.8B-ONNX` |
| Files | `onnx/model_quantized.onnx` + `.onnx_data`, `tokenizer.json`, `config.json` |
| Quantization | int8 (8-bit block weights, 4-bit embeddings, fp16 activations) |
| Download | 0.70 GB |
| Role | default |

## Variants

| Variant | Quantization | Size | Role | Install |
| --- | --- | ---: | --- | --- |
| `q8` * | int8 | 0.70 GB | default | `dtk models download decision-2.0-eos-0.8b` |
| `q4f16` | q4/fp16 | 0.44 GB | edge | `dtk models download decision-2.0-eos-0.8b --variant q4f16` |

`q8` is the default quality build. `q4f16` is smaller and faster but shifts the
score distribution: local max |Δp| vs q8 was **0.113**, while choice and `noul`
stayed within 0.001. Use `q8` when the score probabilities matter.

## Reproducibility

- **Revision:** `6369be38417edb4e1169ad6c42e2b3b848ad7807`
- **q8 hashes (SHA256):**
  - `onnx/model_quantized.onnx` — `113e5981ce1ab913388f585b3edf4eb3a9d490829f4ee5a5de2843bb73b31779`
  - `onnx/model_quantized.onnx_data` — `7762919ced5afbbb42f383afc23ae88ee6e75018792065b2b0e720d8c190aa51`
  - `tokenizer.json` — `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`
  - `config.json` — `4c178792c64c56726ad846f17f8b9b0a044eb109dc373878b3f6c137d311b9a5`
- **q4f16 hashes:** `onnx/model_q4f16.onnx`
  `00f5f93d6d26d89c89e84abecbba393cfbd7dd6785823ae7d2f12e39b5ad96ac`;
  `onnx/model_q4f16.onnx_data`
  `d1a21bf1c95aec97bb3a544b739bf00d0a30ebabd6ec357828467a1692e0cbf4`.
- **Verify:** `dtk models verify decision-2.0-eos-0.8b`
- **Bench:** `uv run python bench/run.py --suite bench/suites/smoke.jsonl --models decision-2.0-eos-0.8b`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H:
  **612.1 ms** q8 (bench smoke; direct 603.5 ms) and **407.4 ms** q4f16 for the one-question smoke case. The
  three-question routing fixture takes **1,765 ms** q8 and **1,045 ms** q4f16.
- Routing example (`The order arrived damaged…`): **returns 0.997** (q8),
  billing 0.00002, technical 0.003; receipt **P(true) 0.999**; urgency
  **“Today” 0.818** (q8) / **0.705** (q4f16).
- The onnx-community card reports q8 max |Δp| **0.032** on 11 questions and
  **0.050** on 30 typed-decisions questions, with no top-answer changes;
  q4f16 reports **0.104** on the 11-question fixtures.

## Contract notes

- Same prompt as Decision 2.0 Sol: `Context / Task type / Question / Options /
  Decision:`, one `<option>{…}</option>` segment per option.
- Graph inputs: `input_ids`, `attention_mask`, `answer_pos`, `option_pos`;
  output: one logit per option.
- `choice`, `noul` and `score` use the same keys/levels as the other Decision
  2.0 models; the prompt is refused above 16,384 tokens, never truncated.

## Known limitations

- English-evaluated; the base Qwen model is multilingual but the decision head
  was not evaluated cross-lingually.
- 0.8B on CPU is still sub-second to seconds; it is not a millisecond router.
- `q4f16` shifts the score distribution; prefer `q8` for scored decisions.
- It scores supplied options; it does not explain or generate.

## Loading each variant

REST uses the standard `model` alias `decision-2.0-eos-0.8b@variant`; there is
no `variant` field in the request body.

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("decision-2.0-eos-0.8b", variant="q8")
```

**CLI**

```bash
dtk models download decision-2.0-eos-0.8b
dtk models use decision-2.0-eos-0.8b
dtk decide --model decision-2.0-eos-0.8b \
  --state "The order arrived damaged yesterday." \
  --q 'route=choice:returns=refunds|billing=charges|technical=bugs'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "decision-2.0-eos-0.8b@q8", "state": "...",
       "questions": {"receipt": {"type": "noul",
                     "instructions": "Does the customer have a receipt?"}}}'
```

## Usage

```bash
dtk models download decision-2.0-eos-0.8b
dtk decide --model decision-2.0-eos-0.8b \
  --state "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today." \
  --q 'route=choice:returns=refunds and replacements|billing=payments and invoices|technical=setup and faults' \
  --q 'receipt=noul:Does the customer have a receipt?' \
  --q 'urgency=score:Routine|Soon|Today' --json
```

## Provenance

ONNX conversion by `onnx-community` of `vllm-sr/Decision-2.0-Eos-0.8B`, the
0.75B model of vLLM Semantic Router's Decision 2.0 family. Apache-2.0. The base
model card reports 53.9 JevArena and 20.1 on Jev Decision Index 0.2.1.
