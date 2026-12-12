# Kivok 0.3B

- **Adapter:** `laya` — fused Laya encoder + decision head
- **License:** Apache-2.0
- **Parameters:** 0.3B · **Architecture:** mmBERT-base + Laya decision head
- **Languages:** Russian and English · **Context:** 1,024 tokens

## Default variant

| | |
|---|---|
| Repo | `gia-uh/kivok-0.3b-ONNX` |
| Files | `onnx/model_fp16.onnx` + `.onnx_data`, `tokenizer.json`, `config.json` |
| Quantization | fp16 |
| Download | 0.68 GB |
| Role | default |

## Variants

| Variant | Quantization | Size | Role | Install |
| --- | --- | ---: | --- | --- |
| `fp16` * | fp16 | 0.68 GB | default | `dtk models download kivok-0.3b` |
| `fp32` | fp32 | 1.32 GB | quality | `dtk models download kivok-0.3b --variant fp32` |

`fp16` halves the download and matched fp32 on every tested case; `fp32` is the
closest to the PyTorch reference. Dynamic int8 was tested and rejected: it moved
probabilities by up to 0.15.

## Reproducibility

- **Revision:** `332363c895fab86af455cd581db80b2c95d3b845`
- **fp16 hashes (SHA256):**
  - `onnx/model_fp16.onnx` — `b1eb0d679744c2e4d049a602e169820b86999486b9cc08f52c0855fe23c5f46f`
  - `onnx/model_fp16.onnx_data` — `d22f677524c61b527dcd35e7cd76eb9de385ab0d48fe65cdc4344ecedf372d02`
  - `tokenizer.json` — `609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f`
  - `config.json` — `9b1a927d305ade72677e84eec7e497cad74d153a34f5baf7640f5dcfb12feba0`
- **fp32 hashes:** `onnx/model.onnx`
  `0d91ca707531c72c3d06bce1fb6dfa62e7e2f39bdd09b950c2b85bf73812e0a5`;
  `onnx/model.onnx_data`
  `a6b074f9ce9513018b57d9f44d3ec6752d6bc771d0b74b973a3e9c77ba0e2c0b`.
- **Verify:** `dtk models verify kivok-0.3b`

## Evidence (2026-12-11)

- CPU p50 after warmup on the reference i7-13620H: **64.2 ms** fp16 and **58.0 ms** fp32 for the one-question password-routing
  smoke case.
- Password-reset example: **password-reset 0.821**, billing 0.012, none 0.167;
  refund P(true) 0.192; urgency **Today 0.730**.
- Parity: fp32 ONNX against PyTorch max `|dlogit|` **8.2e-6**; fp16 against
  fp32 max `|dp|` **1.4e-4**; all argmax equal on four Russian/English cases.
- The source card reports 83.1% on its held-out Russian set and ECE 0.013.

## Contract notes

- Fused graph inputs: `input_ids`, `attention_mask`, `marker_pos`,
  `marker_mask`, `qtype`; outputs `logits` and `act_logits`.
- One sequence per question: `[CLS] <type> question: … [SEP] [MASK] option …
  [SEP] state [SEP]`; apply Laya's temperature before the softmax.
- Supports `choice`, `noul` and `score`; Russian and English.

## Known limitations

- Russian-first; English works but was trained mostly on Russian operational
  data.
- 1,024-token context; longer states are truncated by the adapter.
- It returns a distribution over the supplied options; it does not reason or
  generate text.
- The `act_logits` head is exposed as `action.act_probability`; it is not part
  of the three typed questions.

## Loading

**Library**

```python
from decision_toolkit import DecisionModel

model = DecisionModel("kivok-0.3b")
```

**CLI**

```bash
dtk models download kivok-0.3b
dtk decide --model kivok-0.3b \
  --state "Не могу войти в аккаунт, пишет неверный пароль." \
  --q 'route=choice:password-reset=сброс пароля|billing=оплата|none=не нужен'
```

**REST**

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "kivok-0.3b", "state": "...",
       "questions": {"refund": {"type": "noul",
                     "instructions": "Просит ли пользователь вернуть деньги?"}}}'
```

## Provenance

ONNX conversion by GIA-UH / decision-toolkit of `smolnikov/kivok-0.3b`
(revision `5739091664dc79eaff3c76396d29279e6cd893d5`), a fine-tune of
`convaiinnovations/laya-multilingual` on mmBERT-base. Apache-2.0.
