# FRIDA-Decisions

- **Adapter:** `frida` — packed T5 rows, one scalar margin per option
- **License:** MIT
- **Parameters:** ~823M · **Architecture:** T5 encoder + scalar head
- **Languages:** Russian (71%) and English (29%) · **Context:** 512 state tokens

## Default variant

| | |
|---|---|
| Repo | `ai-forever/FRIDA-Decisions` |
| Files | `onnx/model_int8_pertoken.onnx`, `tokenizer.json`, `decisions_config.json` |
| Quantization | int8 per-token |
| Download | 1.20 GB |
| Role | default |

## Variants

| Variant | Quantization | Size | Role | Install |
| --- | --- | ---: | --- | --- |
| `int8` * | int8 per-token | 1.20 GB | default | `dtk models download frida-decisions` |

The int8 ONNX build is the CPU build. There is no separate fp32 ONNX; the
PyTorch bf16 checkpoint is the reference.

## Reproducibility

- **Revision:** `e8fc105679af2ab44e4c2e52b65d29db58166083`
- **Hashes (SHA256):**
  - `onnx/model_int8_pertoken.onnx` — `09e17f504d100551108d2af96f20d0e8a5b4ee656bf39e18dd092d0115694124`
  - `tokenizer.json` — `4b815f794fc12229913719f4c0223d7f34b2571f6276b3e1758c17827798b826`
  - `decisions_config.json` — `e1131829a3023b17a9ea2a9df7be1ca2eb04d52ad5352c6314e156c9aedf164a`
- **Verify:** `dtk models verify frida-decisions`
- **Bench:** `uv run python bench/run.py --suite bench/suites/smoke.jsonl --models frida-decisions`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H: **467.3 ms** for the
  one-question smoke case (p95 468.6 ms); the three-question Russian fixture
  takes **694.0 ms**.
- Russian support example: topic **login 0.999**, payment 0.001, delivery
  0.0005; urgency **low 0.557** (expected score 0.799); spam **P(true)
  0.003**.
- The official `OnnxJudge` produces the same probabilities and score on the
  fixture; the toolkit normalizes `confidence` to the max probability, while
  FRIDA's API reports an entropy-based confidence.
- The model card reports **0.893** on razvilka (bf16), **0.891** int8, and
  726/735 decisions identical to the bf16 model.

## Contract notes

- Each question is one row: `[state] [question] [option 1] [option 2] …` with a
  block mask (state → itself; question → state + itself; option → state +
  question + itself).
- Graph inputs: `input_ids`, `buckets`, `allowed`; output: `token_scores`;
  a candidate's margin is the mean over its own tokens.
- `choice` uses `key` or `key: description`; `score` uses the level
  descriptions; `noul` uses true/false descriptions and
  `sigmoid(margin_true - margin_false)`.
- The state is cut at 512 tokens; options and instructions have their own caps.
  The adapter marks a truncated state and `strict=True` raises.
- FRIDA's `ranking` primitive is not projected onto the core vocabulary.

## Known limitations

- Russian-first (71% of training); English is supported but secondary.
- 512-token state window; long documents must be split.
- The int8 CPU build is ~0.7 s for a small multi-question request; it is not a
  millisecond router.
- The probability `confidence` exposed by `decision_toolkit` is the normalized
  max probability, not FRIDA's entropy-based confidence.

## Loading the variant

REST uses the standard `model` alias `frida-decisions@int8`; there is no
`variant` field in the request body.

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("frida-decisions", variant="int8")
```

**CLI**

```bash
dtk models download frida-decisions
dtk models use frida-decisions
dtk decide --model frida-decisions \
  --state "Здравствуйте, у меня не приходит код подтверждения уже час." \
  --q 'topic=choice:login=коды и пароли|payment=оплата|delivery=доставка'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "frida-decisions@int8",
       "state": "Здравствуйте, у меня не приходит код подтверждения уже час.",
       "questions": {"spam": {"type": "noul",
                     "instructions": "Является ли сообщение спамом?"}}}'
```

## Usage

```bash
dtk models download frida-decisions
dtk decide --model frida-decisions \
  --state "Здравствуйте, у меня не приходит код подтверждения уже час." \
  --q 'topic=choice:login=коды подтверждения|payment=оплата|delivery=доставка' \
  --q 'urgency=score:низкая|средняя|высокая' \
  --q 'spam=noul:Является ли сообщение спамом?' --json
```

## Provenance

FRIDA-Decisions by УЭСМО / SberAI (`ai-forever`). Based on `ai-forever/FRIDA`
(T5 encoder, MIT). The ONNX int8 build and the packing contract are MIT; the
adapter ports the official packing code (see
`src/decision_toolkit/adapters/_frida_packing.py`).
