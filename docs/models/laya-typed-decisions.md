# Laya Typed-Decisions

- **Adapter:** `laya` — fused encoder + decision head
- **License:** Apache-2.0
- **Parameters:** ~421M · **Architecture:** ModernBERT-large + decision head
- **Language:** English · **Context:** 1,024 tokens

## Default variant

| | |
|---|---|
| Repo | `onnx-community/laya-typed-decisions-ONNX` |
| Files | `onnx/model_fp16.onnx` + `.onnx_data`, `tokenizer.json`, `config.json` |
| Quantization | fp16 |
| Download | 0.80 GB |
| Role | default |

## Variants

| Variant | Quantization | Size | Role | Install |
| --- | --- | ---: | --- | --- |
| `fp16` * | fp16 | 0.80 GB | default | `dtk models download laya-typed-decisions` |
| `fp32` | fp32 | 1.61 GB | quality | `dtk models download laya-typed-decisions --variant fp32` |

The ONNX card reports fp16 max |Δp| **0.006** against fp32, with no top answer
changed.

## Reproducibility

- **Revision:** `79c441b22da79eb3727bb01e8452e29a32cfa548`
- **fp16 hashes (SHA256):**
  - `onnx/model_fp16.onnx` — `94c25ed9a1ebe3f13b85bdbd54cd20ed407fb1993e3993f3deda1bc5662b8ae1`
  - `onnx/model_fp16.onnx_data` — `2565dd3a00465c5c615502894176cdb96a528ad66256dd8d08eb0af3a0f73582`
  - `tokenizer.json` — `6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30`
  - `config.json` — `17276af4594edd2528024d1a23de7905e789f8befe659a47e337aa4ce144a226`
- **fp32 hashes:** `onnx/model.onnx`
  `08a09f491df9efe9d5cbc96d8c5f22a3369951b58c9c64b568db588ab66c21d4`;
  `onnx/model.onnx_data`
  `92778ebb6a278de5a7041b8a2f9449a05172264d99d8cf471a878ec50ae04741`.
- **Verify:** `dtk models verify laya-typed-decisions`
- **Bench:** `uv run python bench/run.py --suite bench/suites/smoke.jsonl --models laya-typed-decisions`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H: **130.5 ms** for the
  one-question smoke case; the three-question fixture takes **375.5 ms** (fp16).
- The ONNX card reports **76.8%** overall on typed-decisions (choice 72.8%,
  score 72.9%, noul 86.2%) for both fp16 and fp32; the upstream card reports
  **0.766** accuracy with ECE **0.213**.
- Local fixture (`billed twice…`): department **billing 0.836**, urgency
  **“blocking” 0.675**, refund **P(true) 0.720**.

## Contract notes

- Same fused Laya graph as the other Laya variants: one sequence per question,
  `[MASK]` option markers, `qtype` and temperatures from `config.json`.
- `choice`, `noul` and `score` share the Laya adapter.
- The input is truncated to `max_len=1024`; the adapter marks truncation and
  `strict=True` raises.

## Known limitations

- **Specialist:** trained on four synthetic workflows (agent-trace, customer
  service, invoices, security); it is not a general-purpose default.
- **Over-confident:** ECE 0.213; the card recommends refitting temperatures on
  your own held-out data before relying on probabilities.
- English only; 1,024-token context; large option sets (>20) degrade.
- The catalog already has `opendecider-nano` (0.796 on typed-decisions), so this
  model is a second specialist rather than a quality upgrade.

## Loading each variant

REST uses the standard `model` alias `laya-typed-decisions@variant`; there is
no `variant` field in the request body.

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("laya-typed-decisions", variant="fp16")
```

**CLI**

```bash
dtk models download laya-typed-decisions
dtk models use laya-typed-decisions
dtk decide --model laya-typed-decisions \
  --state "Hi, we were billed twice for March. Please refund the duplicate." \
  --q 'department=choice:billing=invoices and refunds|technical=bugs|other=anything else'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "laya-typed-decisions@fp16", "state": "...",
       "questions": {"refund": {"type": "noul",
                     "instructions": "Does the user ask for a refund?"}}}'
```

## Usage

```bash
dtk models download laya-typed-decisions
dtk decide --model laya-typed-decisions \
  --state "Hi, we were billed twice for March. Please refund the duplicate." \
  --q 'department=choice:billing=invoices, payments, refunds|technical=bugs, outages|other=anything else' \
  --q 'urgency=score:not urgent|soon|blocking' \
  --q 'refund=noul:Does the user ask for a refund?' --json
```

## Provenance

`convaiinnovations/laya-typed-decisions` by Convai Innovations, Apache-2.0.
ONNX conversion by `onnx-community` from the classic Laya encoder checkpoint;
the conversion card reports fp16/fp32 parity and typed-decisions results.
