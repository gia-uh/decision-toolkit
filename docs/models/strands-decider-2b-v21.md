# Strands Decider 2B v21

- **Adapter:** `strands-decider` — Qwen3.5-2B torso + pointer head
- **License:** Apache-2.0
- **Parameters:** 2B · **Architecture:** Qwen3.5-2B-Base + rank-16 LoRA + pointer head
- **Languages:** multilingual · **Context:** 4,096 tokens

## Default variant

| | |
|---|---|
| Repo | `gia-uh/strands-decider-2b-hobson-v21-ONNX` |
| Files | `onnx/model_q4f16.onnx` + `.onnx_data`, `tokenizer.json`, `config.json` |
| Quantization | 4-bit weights, fp16 activations |
| Download | 1.11 GB |
| Role | default |

## Reproducibility

- **Revision:** `4328ee846c1eb8e3e7929f10e9e1a074e2a0162f`
- **Hashes (SHA256):**
  - `onnx/model_q4f16.onnx` — `73d2036d2ce5a140b6e3f40ca4e4ebb63d109e1c9872ecfec9d1d426cc35ef66`
  - `onnx/model_q4f16.onnx_data` — `380ab926721d454751b250bc4824a0d6aeacb2cacad679a8693f562ebdde7a39`
  - `tokenizer.json` — `a2cdd2e108566b09079afa8d266e9e65e7c280f27b771218237a06de5ba9cd86`
  - `config.json` — `576385f39709a0d584bd4a5848363f88fbdc82a05d1513fb4dff5dcfa08be115`
- **Verify:** `dtk models verify strands-decider-2b-v21`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H: **714.4 ms** per question;
  a three-question call takes about **2.1 s**.
- Five upstream fixture requests (12 choice/noul/score questions, including an
  object state and a multilingual case): ONNX and the PyTorch
  `strands-decider` engine agreed on **12/12** top-1; worst probability delta
  **0.0751**.
- Card example: returns **0.982**, receipt **0.944**, urgency **Today 0.560**
  on ONNX (PyTorch: 0.984, 0.948, 0.544).
- The source card reports 176/231 (76.19%) on JevBench public at 4096, macro
  accuracy 0.773, ECE 0.064, ordinal MAE 0.472.

## Contract notes

- Graph inputs: `input_ids`, `attention_mask`, `answer_pos`, `option_pos`;
  output `logits`.
- Prompt: `<state>…</state>` plus one `<question type="…">` block ending in
  `<answer>`; options are numbered and each option's last token is a pointer.
- Logits are divided by `decider.temperature_by_kind` and softmaxed per question.
- `noul` uses false/true slots; `score` uses level indices with descriptions.

## Known limitations

- 2B model: CPU latency is seconds, not milliseconds.
- One prompt per question; a multi-question call runs the 2B graph once per
  question.
- The q4f16 build moves probabilities by up to 0.075 in our tests, though the
  top choice matched on every tested question.
- Not a chat model or a reasoner; it scores supplied options.
- The source card's JevBench result is not a claim about every domain.

## Loading

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("strands-decider-2b-v21")
```

**CLI**

```bash
dtk models download strands-decider-2b-v21
dtk decide --model strands-decider-2b-v21 \
  --state "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today." \
  --q 'route=choice:returns=refunds and replacements|billing=payments|technical=product faults' \
  --q 'receipt=noul:Does the customer have a receipt?' \
  --q 'urgency=score:Routine|Soon|Today'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "strands-decider-2b-v21", "state": "...",
       "questions": {"receipt": {"type": "noul",
                     "instructions": "Does the customer have a receipt?"}}}'
```

## Provenance

ONNX conversion by GIA-UH / decision-toolkit of
`StrandsAgents/strands-decider-2B-hobson-v21` (revision
`5c9d44fdeb3bc2de8f0d0340f79b7b801671315b`), Apache-2.0. The base model is
`Qwen/Qwen3.5-2B-Base` (Apache-2.0); the base ONNX graphs are from
`onnx-community/Qwen3.5-2B-ONNX-OPT`.
