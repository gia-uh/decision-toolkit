# Vela 3.1 pico 150M

- **Adapter:** `vela3` — UltraBERT encoder + cosine/tau and MLP readout
- **License:** Apache-2.0
- **Parameters:** 153M · **Architecture:** UltraBERT-150M + decision head
- **Languages:** 15 (English, German, French, Spanish, Italian, Portuguese,
  Dutch, Polish, Hungarian, Russian, Arabic, Hindi, Japanese, Korean, Chinese)
- **Context:** 32,768 tokens

## Default variant

| | |
|---|---|
| Repo | `gia-uh/vela3.1-pico-150m-ONNX` |
| Files | `onnx/encoder_q8_xdown.onnx`, `onnx/head.onnx`, `tokenizer.json`, `config.json` |
| Quantization | int8 encoder + fp32 head |
| Download | 0.22 GB |
| Role | default |

## Variants

| Variant | Quantization | Size | Role | Install |
| --- | --- | ---: | --- | --- |
| `int8` * | source int8 encoder + fp32 head | 0.22 GB | default | `dtk models download vela3.1-pico-150m` |
| `fp32` | fp32 fused graph | 0.62 GB | quality | `dtk models download vela3.1-pico-150m --variant fp32` |

The int8 layout is the source package's calibrated int8 encoder plus the
exported head; it is the small, fast build. The fp32 fused graph is the closest
to PyTorch.

## Reproducibility

- **Revision:** `0f7359543d0ec99c9abd61b1e4c2e600f425a9ef`
- **int8 hashes (SHA256):**
  - `onnx/encoder_q8_xdown.onnx` — `c6abb691c8660a244a1828f7fd9681fd7108054b0376d4d7136bcf869df65ace`
  - `onnx/head.onnx` — `3199c4d30281b88ada5602a06fe3a0257f0a311130170d0b32cbc395b3b78f4d`
  - `tokenizer.json` — `38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08`
  - `config.json` — `0f85860e8f52c039619eb3e998a6e8bfcd9e1657d567953011c4d49071c76d7b`
- **fp32 hash:** `onnx/model.onnx`
  `89d5097d9463ee91b5e778509fb424279af8bc004556a421ce4a83833c769990`.
- **Verify:** `dtk models verify vela3.1-pico-150m`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H: **23.5 ms** int8 and **40.7 ms** fp32 for the one-question refund
  smoke case.
- Card example: refund **0.996**, cancel 0.0003, other 0.004; urgent P(true)
  **0.079**.
- Split int8 against PyTorch on five requests (support, flight, technical,
  prompt injection, Spanish refund): **5/5** top-1; largest probability move
  **0.178** on the Spanish case, English cases within **0.047**.
- Fused fp32 against PyTorch on the card example: max `|dlogit|` **2.4e-6**.
- The source card reports 47.17 on the Decision Index 0.3 public part and
  250 ms per decision in int8 on its runtime.

## Contract notes

- Split layout: `encoder` takes `input_ids`/`attention_mask` and returns
  `hidden`; `head` takes `hidden`, `q_pos`, `opt_pos`, `opt_mask`,
  `pool_start`, `pool_end` and returns `logits`.
- Fused layout: one graph with the seven inputs and `logits`.
- Sequence: `[BOS] [Q] instructions [O] option … [SEP_SCHEMA] [SEG_user] state
  [EOS]`; 8 marker tokens come from `config.json -> decision.marker_ids`.
- Supports `choice` and `noul`; the source model's `score` and span/router
  adapters are not part of this export.

## Known limitations

- Decisions only; span and router questions need the source package, not this
  projection.
- The int8 encoder is the source quantization; use `fp32` when calibrated
  probabilities matter more than size.
- 32,768-token limit; the adapter refuses longer inputs instead of truncating.
- The source benchmark is English-first; multilingual quality varies.

## Loading

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("vela3.1-pico-150m")
```

**CLI**

```bash
dtk models download vela3.1-pico-150m
dtk decide --model vela3.1-pico-150m \
  --state "My card was charged twice for order 1182. Please refund the second payment." \
  --q 'intent=choice:refund=money back|cancel=cancel the order|other=something else'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "vela3.1-pico-150m@int8", "state": "...",
       "questions": {"urgent": {"type": "noul",
                     "instructions": "Does the customer need a fast response?"}}}'
```

## Provenance

ONNX conversion by GIA-UH / decision-toolkit of `vllm-sr/vela3.1-pico-150m`
(revision `8d64b784777d2cf7d5527a0edab769bc323c84c1`), Apache-2.0. The int8
encoder is the file shipped in the source package; the decision head is
exported here.
