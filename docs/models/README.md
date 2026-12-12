# Model cards

These are the models available through `decision-toolkit`. Each card explains
how to load and use the model, its variants, the measured evidence and its
known limitations.

| Model | Adapter | Variants (default *) | Pinned | Latency (CPU) | Evidence |
|---|---|---|---|---|---|
| [GLiNER2.5 multi](gliner2.5-multi.md) | `gliner2` | fp16* · 577 MB; fp32 · 1132 MB | `3de2c11f` | 353 ms | 9/15 routing; same as local int8 |
| [GLiNER2.5 multi-Decide](gliner2.5-multi-decide.md) | `gliner2-decide` | fp16* · 575 MB | `9c486ff0` | 106 ms | 5/5 top-1 vs PyTorch |
| [GLiNER2.5-Decide](gliner2.5-decide.md) | `gliner2-decide` | q4f16* · 524 MB; q4f16-mobile · 345 MB | `18271032` | 912 ms | refund 0.944 (card example) |
| [Laya (English)](laya.md) | `laya` | q8* · 528 MB | `cccc9a01` | 514 ms | torch parity: Δp ≤ 0.005 |
| [Julia 1](julia-1.md) | `julia` | fp32* · 618 MB | `82a2fadf` | 329 ms | 100/100 argmax; 8.5e-05 max logit error |
| [OpenDecider nano](opendecider-nano.md) | `opendecider` | q8f16* · 469 MB; fp16 · 792 MB | `5137ae7b` | 530 ms | official build; prompt ported from pinned code |
| [Laya multilingual](laya-multilingual.md) | `laya` | fp16* · 682 MB; fp32 · 1326 MB | `46b77bbf` | 37 ms | fused ONNX; upstream Δp ≤ 0.035 |
| [Laya Typed-Decisions](laya-typed-decisions.md) | `laya` | fp16* · 804 MB; fp32 · 1607 MB | `79c441b2` | 130 ms | 0.766 typed-decisions; ECE 0.213 |
| [Kivok 0.3B](kivok-0.3b.md) | `laya` | fp16* · 679 MB; fp32 · 1323 MB | `332363c8` | 64 ms | fp32 Δlogit 8.2e-6; fp16 Δp 1.4e-4 |
| [Vela 3.1 pico 150M](vela3.1-pico-150m.md) | `vela3` | int8* · 220 MB; fp32 · 615 MB | `0f735954` | 24 ms | 5/5 top-1 vs PyTorch; int8 Δp 0.178 |
| [Open-Jev DeBERTa v3 large](open-jev-deberta-v3-large.md) | `open-jev` | fp16* · 884 MB; fp32 · 1758 MB; q4 · 487 MB; q4f16 · 357 MB | `7c79f25b` | 241 ms | 0.854 in-domain; 0.690 OOD (upstream) |
| [Strands Decider 2B](strands-decider-2b.md) | `strands-decider` | q4f16* · 1114 MB; q8 · 1821 MB | `31a83e02` | 719 ms | reference fixture max Δp 0.018 |
| [Strands Decider 2B v21](strands-decider-2b-v21.md) | `strands-decider` | q4f16* · 1114 MB | `4328ee84` | 714 ms | 12/12 top-1 vs PyTorch; Δp 0.075 |
| [Decision 2.0 Sol 2B](decision-2.0-sol-2b.md) | `decision2` | q4f16* · 1047 MB; q8 · 1722 MB | `5b3478e0` | 704 ms | 29.5 DI 0.2.1; q4f16/q8 max Δp 0.037 |
| [Decision 2.0 Eos 0.8B](decision-2.0-eos-0.8b.md) | `decision2` | q8* · 697 MB; q4f16 · 440 MB | `6369be38` | 612 ms | 20.1 DI 0.2.1; q4f16/q8 score Δp 0.113 |
| [DecisionTune 1.0](decisiontune-1.0.md) | `decision-tune` | fp32* · 1507 MB | `fc8bed9a` | 105 ms | 29.57 DI 0.2.1; card example reproduced |
| [FRIDA-Decisions](frida-decisions.md) | `frida` | int8* · 1199 MB | `e8fc1056` | 467 ms | 0.891 razvilka int8; matches official OnnxJudge |

A `*` marks the default. To inspect sizes, hashes and exact commands, run
`dtk models variants <id>` or read [Variants and quantization](../VARIANTS.md).
For cache locations, offline installs and model selection, see
[Models and the model cache](../MODELS.md).

Latencies above are CPU measurements. Reproducible post-warmup measurements
and the exact command are in [BENCH.md](../BENCH.md).
