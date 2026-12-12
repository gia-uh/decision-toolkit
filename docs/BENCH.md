# Benchmarks and calibration

The reproducible harness lives in [`bench/`](https://github.com/gia-uh/decision-toolkit/tree/main/bench). It is intentionally
outside the installed package.

## What it measures

1. **Parity/regression** — each case has an `expected` answer; the harness fails
   if the pinned model stops matching.
2. **Steady-state latency** — p50/p95 after a warmup decision, not first-call
   initialization.
3. **Calibration** — Brier score, ECE and threshold coverage on cases with
   `labels`.

The included suite is a small fixed smoke/regression suite, not a general
quality benchmark.

## Reproduce

```bash
uv run python bench/run.py \
  --suite bench/suites/smoke.jsonl \
  --repeats 3 \
  --output bench/results/2026-10-20-smoke.json

uv run python bench/run.py \
  --suite bench/suites/calibration.jsonl \
  --repeats 1 \
  --output bench/results/2026-10-20-calibration.json
```

Models must already be cached; the harness never downloads.

## Current evidence (2026-10-20)

Environment: Python 3.12.7, ONNX Runtime 1.23.2, tokenizers 0.22.1, numpy
2.3.4, Linux x86_64, Intel i7-13620H.

| Model | Variant | p50 ms | p95 ms | Parity |
|---|---|---:|---:|---:|
| `gliner2.5-multi` | fp16 | 177.1 | 186.8 | 1/1 |
| `gliner2.5-decide` | q4f16 | 292.9 | 294.8 | 1/1 |
| `laya` | q8 | 262.7 | 290.1 | 1/1 |
| `julia-1` | fp32 | 16.6 | 16.7 | 1/1 |
| `opendecider-nano` | q8f16 | 273.9 | 279.0 | 1/1 |

Calibration smoke (`gliner2.5-multi`, 10 synthetic routing cases): accuracy
`0.60`, Brier `0.173`, ECE `0.247`.

2026-12-11 catalog update (Python 3.13.2, ONNX Runtime 1.31.0, post-warmup,
one smoke case per model):

| Model | Variant | p50 ms | p95 ms | Parity |
|---|---|---:|---:|---:|
| `decision-2.0-sol-2b` | q4f16 | 704.0 | 709.2 | 1/1 |
| `decisiontune-1.0` | fp32 | 104.7 | 105.3 | 1/1 |
| `frida-decisions` | int8 | 467.3 | 468.6 | 1/1 |

Full evidence: `bench/results/2026-12-11-phase1.json`.

Eos 0.8B follow-up: q8 p50 612.1 ms (p95 612.1), parity 1/1
(`bench/results/2026-12-11-eos.json`).

Laya Typed follow-up: fp16 p50 130.5 ms (p95 130.9), parity 1/1
(`bench/results/2026-12-11-laya-typed.json`).

2026-10-21 audit of the three added models (Python 3.13.2, ONNX Runtime
1.31.0, post-warmup, one smoke case):

| Model | Variant | p50 ms | Parity |
|---|---|---:|---:|
| `laya-multilingual` | fp16 | 37.4 | 1/1 |
| `open-jev-deberta-v3-large` | fp16 | 241.2 | 1/1 |
| `strands-decider-2b` | q4f16 | 719.3 | 1/1 |

2026-12-11 additions (Python 3.13.2, ONNX Runtime 1.31.0, post-warmup):

| Model | Variant | p50 ms | Parity |
|---|---|---:|---:|
| `gliner2.5-multi-decide` | fp16 | 106.1 | 5/5 |
| `kivok-0.3b` | fp16 | 64.2 | 4/4 |
| `vela3.1-pico-150m` | int8 | 23.5 | 5/5 |
| `vela3.1-pico-150m` | fp32 | 40.7 | 1/1 |
| `strands-decider-2b-v21` | q4f16 | 714.4 | 12/12 |

Full evidence, per-case answers and environment metadata:
[`bench/results/2026-10-20-smoke.json`](https://github.com/gia-uh/decision-toolkit/blob/main/bench/results/2026-10-20-smoke.json)
and
[`bench/results/2026-10-20-calibration.json`](https://github.com/gia-uh/decision-toolkit/blob/main/bench/results/2026-10-20-calibration.json).

## Interpreting latency

The model cards retain the historical cold-start measurements used when each
variant was admitted. The harness reports **post-warmup steady-state** latency,
which is lower. Compare like with like: use the harness when comparing commits
or machines; use the card values only as historical reference measurements.

## Adding a case

Add a line to the suite with `id`, `model`, `state`, `questions`, and either
`expected` (regression) and/or `labels` (calibration). Keep cases stable; if an
expected model behavior changes, update the case only with a documented reason.
