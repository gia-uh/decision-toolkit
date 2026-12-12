# GLiNER2.5 multi-Decide

- **Adapter:** `gliner2-decide` — schema-conditioned encoder + shared classifier
- **License:** Apache-2.0
- **Parameters:** 287M · **Architecture:** mDeBERTa-v3-base + classifier
- **Languages:** multilingual · **Context:** 512 tokens

## Default variant

| | |
|---|---|
| Repo | `gia-uh/gliner2.5-multi-decide-ONNX` |
| Files | `onnx/model_fp16.onnx` + `.onnx_data`, `tokenizer.json`, `config.json` |
| Quantization | fp16 |
| Download | 0.57 GB |
| Role | default |

## Reproducibility

- **Revision:** `9c486ff0f36f25ff216fd5f1b6046056c2fbc8ec`
- **Hashes (SHA256):**
  - `onnx/model_fp16.onnx` — `2c9c0a0546531637964209cd574b9753050023b9f49d2a9ac5e1fc469688d1e9`
  - `onnx/model_fp16.onnx_data` — `c5ab037f66b710edcb411773e5ce2a682caa8bc8ed9f9a7e0d20f25e7d09a1f3`
  - `tokenizer.json` — `c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a`
  - `config.json` — `24dbc785323a962fc73cef7206c85cd9d8639334e406c8a2c5794c1e28a2ea00`
- **Verify:** `dtk models verify gliner2.5-multi-decide`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H: **106.1 ms** for a nine-label
  customer-support request.
- Five real requests (English support, banking, travel, sentiment and a Spanish
  refund): ONNX and PyTorch `AutoExtractor.classify_text` agreed on **5/5**
  top-1 labels (`refund_request`, `beneficiary_add`, `change`,
  `refund_request`, `positive`).
- fp16 against fp32 on the subscription example: max `|dp|` **2.4e-4**.
- The source card reports 56.7% exact match on `fastino/fast-decisions`.

## Contract notes

- Fused graph inputs: `input_ids`, `attention_mask`, `marker_positions`; output
  `logits`, one per `[L]` label marker.
- Schema: `( [P] instructions ( [L] label … ) ) [SEP_STRUCT] [SEP_TEXT] words`;
  softmax over one question's markers.
- Supports `choice`, `noul` and `score`; one label per question.
- 512-token encoder limit; longer documents need chunking.

## Known limitations

- Single-label softmax: the source model can also do multi-label tagging, but
  this projection reads the shared logits as one choice per question.
- The source benchmark is English; multilingual quality varies by language.
- It classifies into the labels it is given; it does not reason or explain.
- Probabilities are the source model's; no recalibration was applied.

## Loading

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("gliner2.5-multi-decide")
```

**CLI**

```bash
dtk models download gliner2.5-multi-decide
dtk decide --model gliner2.5-multi-decide \
  --state "My subscription renewed and the service is down. Can I get a refund?" \
  --q 'intent=choice:refund_request=refund|cancel_subscription=cancel|other=none of these'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "gliner2.5-multi-decide", "state": "...",
       "questions": {"intent": {"type": "choice", "instructions": "Classify.",
                     "criteria": {"refund_request": "a refund", "other": "other"}}}}'
```

## Provenance

ONNX conversion by GIA-UH / decision-toolkit of
`fastino/GLiNER2.5-multi-Decide` (revision
`36e46e4c94b7307e8bd59b23b6dfa36519a23269`), Apache-2.0. The encoder is
mDeBERTa-v3-base (MIT).
