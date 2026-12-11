# DecisionTune 1.0

- **Adapter:** `decision-tune` — `[MASK]` option markers with a linear readout
- **License:** Apache-2.0
- **Parameters:** ~395M · **Architecture:** ModernBERT-large + linear head
- **Language:** English · **Context:** 8,192 tokens

## Default variant

| | |
|---|---|
| Repo | `decision-tune/decisiontune-1.0` |
| Files | `onnx/model.onnx`, `tokenizer.json`, `config.json` |
| Quantization | fp32 |
| Download | 1.51 GB |
| Role | default |

## Variants

| Variant | Quantization | Size | Role | Install |
| --- | --- | ---: | --- | --- |
| `fp32` * | fp32 | 1.51 GB | default | `dtk models download decisiontune-1.0` |

There is no public quantized ONNX build. The fp32 build is the one measured
here; an int8 conversion would need a new pinned artifact and its own parity
check.

## Reproducibility

- **Revision:** `fc8bed9a4f8e0f64f2769e761e036b2ae555f78d`
- **Hashes (SHA256):**
  - `onnx/model.onnx` — `cb78a8217d627fd7b17335c5d849184bd470d9c3d4dbc0537de7831162bd4c94`
  - `tokenizer.json` — `6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30`
  - `config.json` — `de3aa35c31c0b6a7e1eed42c7f6195d20f6092c9846b1447888e42f914809890`
- **Verify:** `dtk models verify decisiontune-1.0`
- **Bench:** `uv run python bench/run.py --suite bench/suites/smoke.jsonl --models decisiontune-1.0`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H: **104.7 ms** for the
  one-question smoke case (p95 105.3 ms); the two-question fixture (team +
  refund) takes **196.2 ms**.
- The card's example reproduces exactly: `The order arrived broken.` →
  **shipping 0.712**, tech 0.209, billing 0.079; refund question
  **P(true) 0.996**.
- The model card reports **29.57** on Decision Index 0.2.1 (second seed 29.13)
  and 50/50 parity rows between PyTorch, ONNX and MLX.

## Contract notes

- Sequence: `[CLS] question [SEP] [MASK] option… [SEP] state [SEP]`.
- Graph inputs: `input_ids`, `attention_mask`, `positions` (rank 1); output:
  one logit per `[MASK]` marker.
- Probabilities are a plain softmax; there is no calibration temperature.
- `choice` and `noul` only. A yes/no question uses the options `yes` / `no`.
- The sequence is refused above 8,192 tokens; it is never truncated.

## Known limitations

- English only.
- No `score` primitive.
- Probabilities are uncalibrated option scores; use confidence to rank, not as
  a true probability. Validate thresholds on your own data.
- The model compares the options with each other; adding or removing options
  can change the answer. Describe options with short text, not one-word labels.

## Loading the variant

REST uses the standard `model` alias `decisiontune-1.0@fp32`; there is no
`variant` field in the request body.

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("decisiontune-1.0", variant="fp32")
```

**CLI**

```bash
dtk models download decisiontune-1.0
dtk models use decisiontune-1.0
dtk decide --model decisiontune-1.0 \
  --state "The order arrived broken." \
  --q 'team=choice:billing=charges|shipping=delivery|tech=bugs'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "decisiontune-1.0@fp32", "state": "The order arrived broken.",
       "questions": {"refund": {"type": "noul",
                     "instructions": "Is the customer asking for a refund?"}}}'
```

## Usage

```bash
dtk models download decisiontune-1.0
dtk decide --model decisiontune-1.0 \
  --state "The order arrived broken. I want my money back." \
  --q 'team=choice:billing=charges and refunds|shipping=delivery and damage|tech=bugs and login' \
  --q 'refund=noul:Is the customer asking for a refund?' --json
```

## Provenance

DecisionTune 1.0 by DecisionTune / hotin.ai. Base model
`answerdotai/ModernBERT-large` (Apache-2.0). The card reports 29.57 on Decision
Index 0.2.1 and a 50-row parity check across PyTorch, ONNX and MLX.
