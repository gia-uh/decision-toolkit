# decision-toolkit

[![PyPI](https://img.shields.io/pypi/v/decision-toolkit?style=flat-square)](https://pypi.org/project/decision-toolkit/)
[![CI](https://github.com/gia-uh/decision-toolkit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gia-uh/decision-toolkit/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue?style=flat-square)](https://gia-uh.github.io/decision-toolkit/)

Local-first toolkit around **open-weights decision models**: typed **choice /
yes-no (`noul`) / score** questions over a state (text or JSON), answered with a
**calibrated probability for every option** — no generated text, no parsing.

One **ONNX engine** (`onnxruntime`), in-process, on CPU. One **adapter per model
contract** (how a model is fed and read). Three thin surfaces over the same API:
**library**, **CLI** and **REST**.

**Co-developed by [GIA-UH](https://github.com/gia-uh) and [Syalia S.R.L.](https://github.com/syalia-srl).**

**Documentation:** <https://gia-uh.github.io/decision-toolkit/>. Start with
[Quickstart](https://gia-uh.github.io/decision-toolkit/QUICKSTART/) for the library, REST
and CLI. `dtk --help` and every subcommand help also include runnable examples.
See [Models](https://gia-uh.github.io/decision-toolkit/MODELS/) for the cache and
variants, and [Troubleshooting](https://gia-uh.github.io/decision-toolkit/TROUBLESHOOTING/)
when a command fails.

## Installation

```bash
uv pip install decision-toolkit              # library + CLI; add [onnx] to run models
uv pip install "decision-toolkit[onnx]"      # + onnxruntime, tokenizers (the model runtime)
uv pip install "decision-toolkit[onnx,server]" # + REST server (FastAPI)
```

The project is managed with [uv](https://docs.astral.sh/uv/) and ships a committed `uv.lock`. Published
wheels remain compatible with `pip` for environments that do not use uv.

PyPI: <https://pypi.org/project/decision-toolkit/0.5.0/>. See
[docs/RELEASE.md](https://github.com/gia-uh/decision-toolkit/blob/main/docs/RELEASE.md)
for the Trusted Publishing flow and clean-install checks.

## Three ways to use it

**1. As a library (primary interface)**

```python
from decision_toolkit import DecisionModel, choice, noul, score

# download once: dtk models download gliner2.5-multi
model = DecisionModel("gliner2.5-multi")

answer = model.decide(
    state="Meeting with Acme: we agreed a 10% discount and will sign next week.",
    questions={
        "cat": choice("What kind of record is this?", {
            "meeting": "a meeting or call with topics, decisions and actions",
            "tasks": "things to do, with dates or owners",
            "contact": "a person's details: name, role, company, phone, email",
            "idea": "an idea, reflection, observation or question",
            "other": "a greeting, small talk or anything else",
        }),
        "urgent": noul("Does it need a reply today?"),
    },
)
answer["cat"].choice          # 'meeting'
answer["cat"].confidence      # 0.77
answer["urgent"].noul         # probability of "true"
```

```python
verdict = model.classify(
    "Remind me: dentist next Tuesday at 9 am.",
    {"reminder": "an event with a date or time",
     "task": "a list of things to do",
     "idea": "an idea or reflection"},
    threshold=0.6,
)
verdict.label, verdict.confidence, verdict.below_threshold
```

The core is the **superset** of the surfaces. It also exposes lifecycle,
usage, batch/async, capabilities and structured events:

```python
from decision_toolkit import DecisionModel, request_context, noul

with DecisionModel("gliner2.5-multi", strict=True) as model:
    model.warmup()
    with request_context("req-42"):
        decision = model.decide("Customer wants a refund today.",
                                {"urgent": noul("Does it need a reply today?")})
    batch = model.decide_many(["first state", "second state"],
                              {"urgent": noul("Today?")})

decision["urgent"].confidence       # normalized probability
decision.usage.to_dict()            # input/output tokens + estimated flag
decision.latency_ms                 # per-decision latency
decision.request_id                 # 'req-42'
decision.truncated, decision.warnings
```

`strict=True` turns silent truncation into `TruncationError`. Capabilities are
validated before inference (`box`/assets are rejected by text-only models).
Custom adapters can be registered with `register_adapter`; local ONNX models
can be opened with `DecisionModel.from_onnx(...)`. See
[docs/CORE.md](https://github.com/gia-uh/decision-toolkit/blob/main/docs/CORE.md) for the full API contract, error taxonomy,
logging events and the expressiveness inventory.

**2. As a CLI**

```bash
dtk models list --quant                          # every variant, default, cache state
dtk models variants gliner2.5-multi --json       # real variants (quant, size, role)
dtk models download gliner2.5-multi --variant fp32  # install another quantization
dtk models use gliner2.5-multi --variant fp32       # select it persistently
dtk models current --json                        # includes the current variant
dtk decide --model gliner2.5-multi \
    --state "Meeting with Acme: 10% discount, sign next week." \
    --questions-file questions.yaml --json
dtk decide --model gliner2.5-multi \
    --input-jsonl states.jsonl --questions-file questions.yaml \
    --output-jsonl decisions.jsonl --batch-size 32
dtk classify --model gliner2.5-multi \
    --text "Dentist next Tuesday at 9" --labels "reminder,task,idea" \
    --threshold 0.6 --json
dtk config list --json
dtk models verify --all --json
```

`dtk` has consistent exit codes (`0` ok, `1` runtime, `2` usage, `3`
verification), `--json` everywhere, quiet/verbose modes and no tracebacks for
expected failures. See [docs/CLI.md](https://github.com/gia-uh/decision-toolkit/blob/main/docs/CLI.md) for questions files, JSONL
batch, custom `--adapter/--files`, config and completion.

**3. As a REST service (optional extra)**

```bash
uv pip install "decision-toolkit[onnx,server]"
dtk serve --model gliner2.5-multi --warmup \
  --api-key "$DECISION_TOOLKIT_API_KEY" \
  --log-format json
```

Endpoints: `POST /v1/systemone` (TypeSafe System One), `POST /v1/decisions`
(OpenAI Decisions beta), `GET /v1/models` (OpenAI shape),
`GET /v1/decision-models` (rich catalog), `GET /v1/info`, `GET /health`,
`GET /ready`. Requests select `model`; quantization is selected with the model
alias `id@variant` (for example `gliner2.5-multi@fp32`). There is no `variant`
field in either public request body. System One request validation uses the TypeSafe
`422 {"detail": [...]}` shape; OpenAI Decisions uses its
`{"error": {...}}` envelope. Every response carries `x-request-id`.
A standard System One client that sends `model`, `state` and `questions` can
point at `http://localhost:8000`; image/asset and `box` requests are outside the
current text-only subset.
See [docs/REST.md](https://github.com/gia-uh/decision-toolkit/blob/main/docs/REST.md) for the pinned contracts, limits, auth and
the standard-evolution process.

## Models and variants

The catalog lists models that are runnable with the toolkit today. Every entry
has a real ONNX export, verified files and measured behavior; nothing is listed
as a placeholder.

| id | adapter | verification | variants (default *) |
| --- | --- | --- | --- |
| `gliner2.5-multi` | `gliner2` | verified end-to-end (9/15, 353 ms) | `fp16`* (577 MB); `fp32` (1132 MB) |
| `gliner2.5-multi-decide` | `gliner2-decide` | 5/5 top-1 vs PyTorch; fp16 Δp 2.4e-4 (106 ms) | `fp16`* (575 MB) |
| `gliner2.5-decide` | `gliner2-decide` | fused export verified (refund 0.944, 912 ms; English-only) | `q4f16`* (524 MB); `q4f16-mobile` (345 MB) |
| `laya` | `laya` | verified against torch (Δp ≤ 0.005) | `q8`* (528 MB) |
| `julia-1` | `julia` | verified: 100/100 argmax parity, 329 ms | `fp32`* (618 MB) |
| `opendecider-nano` | `opendecider` | official build; prompt ported from pinned code (530 ms) | `q8f16`* (469 MB); `fp16` (792 MB) |
| `laya-multilingual` | `laya` | fused ONNX; upstream parity (37 ms) | `fp16`* (682 MB); `fp32` (1326 MB) |
| `laya-typed-decisions` | `laya` | 0.766 typed-decisions; ECE 0.213; fp16 parity Δp 0.006 (130 ms) | `fp16`* (804 MB); `fp32` (1607 MB) |
| `kivok-0.3b` | `laya` | 4/4 parity: fp32 Δlogit 8.2e-6, fp16 Δp 1.4e-4 (64 ms) | `fp16`* (679 MB); `fp32` (1323 MB) |
| `vela3.1-pico-150m` | `vela3` | 5/5 top-1 vs PyTorch; int8 Δp 0.178 (24 ms) | `int8`* (220 MB); `fp32` (615 MB) |
| `open-jev-deberta-v3-large` | `open-jev` | Open-Jev DeBERTa v3 large reproduction; 0.854 in-domain (241 ms) | `fp16`* (884 MB); `fp32` (1758 MB); `q4` (487 MB); `q4f16` (357 MB) |
| `strands-decider-2b` | `strands-decider` | reference fixture match (719 ms) | `q4f16`* (1114 MB); `q8` (1821 MB) |
| `strands-decider-2b-v21` | `strands-decider` | 12/12 top-1 vs PyTorch; Δp 0.075 (714 ms) | `q4f16`* (1114 MB) |
| `decision-2.0-sol-2b` | `decision2` | 29.5 on Decision Index 0.2.1; 52.1 JevArena; q4f16/q8 Δp ≤ 0.037 (704 ms) | `q4f16`* (1047 MB); `q8` (1722 MB) |
| `decision-2.0-eos-0.8b` | `decision2` | 20.1 on Decision Index 0.2.1; 53.9 JevArena; q4f16 vs q8 score Δp 0.113 (612 ms q8) | `q8`* (697 MB); `q4f16` (440 MB) |
| `decisiontune-1.0` | `decision-tune` | 29.57 on Decision Index 0.2.1; card example reproduced (105 ms) | `fp32`* (1507 MB) |
| `frida-decisions` | `frida` | 0.893 razvilka bf16 / 0.891 int8; matches official OnnxJudge (467 ms) | `int8`* (1199 MB) |

Each variant has a REST alias in the form `id@variant`; `dtk models list` prints
the alias next to every variant.

Per-model cards with the contract, measured evidence and known limitations:
[docs/models](https://github.com/gia-uh/decision-toolkit/tree/main/docs/models).

## Variants and quantization

A quantization is a **variant** of a model: a real, pinned ONNX build with its
own repo files, size and role. A `*` in the table above marks the default.
`dtk models list` always shows every catalogued variant and what is cached:

```bash
dtk models list                      # one row per variant; * = default
dtk models list --quant              # accepted for compatibility; quant is always shown
dtk models variants gliner2.5-multi  # full details for one model
```

`dtk models download` fetches a variant into the model cache; it does not change
the active selection. Downloading one quantization does not remove the others:

```bash
dtk models download gliner2.5-multi                     # default fp16
dtk models download gliner2.5-multi --variant fp32      # quality build
dtk models download opendecider-nano --variant fp16     # quality build
dtk models download gliner2.5-multi --variant fp32 --dry-run
```

Select a downloaded variant persistently, or use it for one request:

```bash
dtk models use gliner2.5-multi --variant fp32
dtk models current --json          # {"current": "...", "variant": "fp32"}
dtk decide --model gliner2.5-multi --variant fp16 --state "..." --q 'cat=choice:a|b'
```

From Python: `DecisionModel("gliner2.5-multi", variant="fp32")`. In REST,
quantizations are **model aliases**: use `"model": "gliner2.5-multi@fp32"` in the
standard `model` field. The base id uses the server/persisted default. There is
no `variant` field in the request body; `/v1/models` lists both the base model
and every alias, and two aliases can be loaded concurrently.

A variant becomes default only after passing the verification criteria (top-1 ≥ 99%,
mean |Δp| ≤ 0.02, accuracy delta ≤ 1 pp against the fp32 build on a fixed
sample) and measuring latency on CPU. Unverified conversions are not catalogued
and never become a silent fallback. See [Variants and quantization](https://gia-uh.github.io/decision-toolkit/VARIANTS/)
for the complete table, cache behavior and commands.

## Operations

The server has bounded inference concurrency (`--max-concurrent`), an optional
per-key rate limiter (`--rate-limit`, 429 + `Retry-After`), Prometheus metrics
at `/metrics`, and optional OpenTelemetry spans (`--tracing`). Saturation
returns 503 `server_busy` instead of building an unbounded queue. State and
question text never become log/metric labels.

```bash
dtk serve --model gliner2.5-multi --warmup --max-concurrent 4 \
  --rate-limit 120 --rate-window 60
uv run python bench/load.py --base-url http://127.0.0.1:8000 \
  --concurrency 10 --requests 30
```

See [docs/OPERATIONS.md](https://github.com/gia-uh/decision-toolkit/blob/main/docs/OPERATIONS.md) for metric names, alerts, the
runbook and the multi-worker caveat.

## Reproducibility

Every catalog variant is pinned to a real HuggingFace **commit SHA** and carries
a **SHA256 per file**, including external `.onnx.data` files. Downloads reject
mismatches and verification treats the catalog hashes as the source of truth:

```bash
dtk models verify --all --json    # exit 3 if any file/hash/session fails
```

Latency/parity/calibration evidence is reproducible with the harness in
[`bench/`](https://github.com/gia-uh/decision-toolkit/tree/main/bench) and documented in [docs/BENCH.md](https://github.com/gia-uh/decision-toolkit/blob/main/docs/BENCH.md). CI runs
lint, unit/contract tests and a CLI smoke from source on Python 3.12/3.13.

Wheel, sdist and Trusted Publishing releases are documented in
[RELEASE.md](https://github.com/gia-uh/decision-toolkit/blob/main/docs/RELEASE.md).
See [CHANGELOG.md](https://github.com/gia-uh/decision-toolkit/blob/main/CHANGELOG.md), [CONTRIBUTING.md](https://github.com/gia-uh/decision-toolkit/blob/main/CONTRIBUTING.md),
[SECURITY.md](https://github.com/gia-uh/decision-toolkit/blob/main/SECURITY.md) and
[THIRD_PARTY_NOTICES.md](https://github.com/gia-uh/decision-toolkit/blob/main/THIRD_PARTY_NOTICES.md).

## Custom ONNX (at your own risk)

You can run any ONNX file with an adapter you trust — outside the
catalog:

```python
model = DecisionModel.from_onnx(
    "./my-model",
    adapter="gliner2",              # the layout you declare
    files={"encoder": "encoder.onnx", "classifier": "classifier.onnx",
           "tokenizer": "tokenizer.json"},
)
# no parity, no license check, no support
```

Third-party layouts can be registered in-process:

```python
from decision_toolkit import register_adapter
register_adapter("my-layout", MyAdapter)
```

Custom models do not appear in `dtk models list`; the toolkit never guesses a
layout. If a model deserves support, it goes through catalog review.

## Development

```bash
uv sync --all-extras                 # locked dev, ONNX, server and tracing env
uv run pytest -q                     # fast suite (no model downloads)
uv run pytest -m integration -o addopts=""   # real model, opt-in
```

`uv sync` installs the project in editable mode and resolves every dependency
from `uv.lock`. CI runs the same commands on Python 3.12/3.13. See
[CONTRIBUTING.md](https://github.com/gia-uh/decision-toolkit/blob/main/CONTRIBUTING.md).

## License

MIT — see [LICENSE](https://github.com/gia-uh/decision-toolkit/blob/main/LICENSE).
