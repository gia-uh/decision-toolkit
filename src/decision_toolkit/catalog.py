"""`decision_toolkit.catalog` — the curated library of runnable models.

The catalog contains **only models that are runnable today** (`m0`): a clean
license, an adapter whose contract we implement from a real export, a verified
ONNX build on the Hub, and measured parity/latency. Researched-but-unavailable
models (planned, conversion pending, broken exports) live in ``docs/ROADMAP.md``
and are deliberately absent here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .errors import ModelNotFoundError


@dataclass(frozen=True)
class Capabilities:
    """What a model can actually do, independent of any wire contract.

    These are semantic capabilities, not REST fields.  The core validates
    requests against them before loading a model, so an unsupported question
    fails with ``UnsupportedCapabilityError`` instead of a backend error.
    """

    question_types: tuple[str, ...] = ("choice", "noul", "score")
    max_options: int | None = 255
    max_score_levels: int | None = 10
    max_context_tokens: int | None = None
    languages: tuple[str, ...] = ("en",)
    multimodal: bool = False
    multi_label: bool = False
    batch: bool = False
    usage: bool = True

    def supports(self, question_type: str) -> bool:
        return str(question_type) in self.question_types

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_types": list(self.question_types),
            "max_options": self.max_options,
            "max_score_levels": self.max_score_levels,
            "max_context_tokens": self.max_context_tokens,
            "languages": list(self.languages),
            "multimodal": self.multimodal,
            "multi_label": self.multi_label,
            "batch": self.batch,
            "usage": self.usage,
        }


@dataclass(frozen=True)
class Variant:
    """One downloadable build of a model (quantization + layout).

    ``parity`` holds the measured correctness evidence against a baseline, e.g.
    ``{"baseline": "torch ...", "cases": 100, "top1": 1.0,
    "max_abs_logit_error": 8.5e-05}``. It is data, not prose: the default choice
    and its audit trail live in the catalog.
    """

    name: str
    repo: str
    files: Mapping[str, str]      # role -> path inside the repo
    quant: str                    # fp32 | fp16 | int8 | q4 ...
    size_mb: float
    role: str = "default"         # default | quality | edge
    revision: str | None = None
    extra_files: tuple[str, ...] = ()   # external data (.onnx.data), checksums...
    notes: str = ""
    verified_at: str | None = None
    latency_ms_p50: float | None = None
    parity: Mapping[str, Any] | None = None
    sha256: Mapping[str, str] = field(default_factory=dict)        # role -> sha256
    extra_sha256: Mapping[str, str] = field(default_factory=dict)  # relative path -> sha256


@dataclass(frozen=True)
class CatalogModel:
    """One runnable model, with its real downloadable variants."""

    id: str
    name: str
    adapter: str
    license: str
    params: str
    architecture: str
    languages: str = "en"
    status: str = "m0"
    variants: tuple[Variant, ...] = ()
    notes: str = ""
    capabilities: Capabilities = field(default_factory=Capabilities)

    @property
    def default_variant(self) -> Variant | None:
        for variant in self.variants:
            if variant.role == "default":
                return variant
        return self.variants[0] if self.variants else None

    @property
    def info(self) -> ModelInfo:
        """Typed metadata for the public API (catalog + capabilities)."""
        return ModelInfo(
            id=self.id,
            name=self.name,
            adapter=self.adapter,
            license=self.license,
            params=self.params,
            architecture=self.architecture,
            languages=self.languages,
            status="available",
            capabilities=self.capabilities,
            variants=self.variants,
            notes=self.notes,
        )


@dataclass(frozen=True)
class ModelInfo:
    """Public model metadata: identity, provenance and capabilities."""

    id: str
    name: str
    adapter: str
    license: str
    params: str
    architecture: str
    languages: str
    status: str
    capabilities: Capabilities
    variants: tuple[Variant, ...] = ()
    notes: str = ""

    @property
    def default_variant(self) -> Variant | None:
        for variant in self.variants:
            if variant.role == "default":
                return variant
        return self.variants[0] if self.variants else None

    def to_dict(self) -> dict[str, Any]:
        default = self.default_variant
        return {
            "id": self.id,
            "name": self.name,
            "adapter": self.adapter,
            "license": self.license,
            "params": self.params,
            "architecture": self.architecture,
            "languages": self.languages,
            "status": self.status,
            "capabilities": self.capabilities.to_dict(),
            "default_variant": default.name if default else None,
            "variants": [
                {
                    "name": variant.name,
                    "alias": f"{self.id}@{variant.name}",
                    "quant": variant.quant,
                    "size_mb": variant.size_mb,
                    "role": variant.role,
                    "repo": variant.repo,
                    "revision": variant.revision,
                    "verified_at": variant.verified_at,
                    "latency_ms_p50": variant.latency_ms_p50,
                    "parity": dict(variant.parity) if variant.parity else None,
                    "sha256": dict(variant.sha256),
                    "extra_sha256": dict(variant.extra_sha256),
                }
                for variant in self.variants
            ],
            "notes": self.notes,
        }


CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        id="gliner2.5-multi",
        name="GLiNER2.5 multi (v1 + classifier)",
        adapter="gliner2",
        license="apache-2.0",
        params="287M",
        architecture="GLiNER2.5 multi-v1",
        languages="multi",
        status="m0",
        capabilities=Capabilities(languages=("multi",)),
        notes="Base v1 export with classifier head, verified end-to-end: public fp16 export "
              "downloaded and run (9/15 routing, 353 ms CPU), same accuracy as the local "
              "int8 build.",
        variants=(
            Variant(
                name="fp16",
                repo="jugaadsrl/gliner2.5-multi-v1-onnx",
                files={
                    "encoder": "fp16_25/encoder_fp16.onnx",
                    "classifier": "fp32_25/classifier_fp32.onnx",
                    "tokenizer": "fp16_25/tokenizer.json",
                },
                quant="fp16",
                size_mb=577.1,
                role="default",
                revision="3de2c11f55853b7919f985a59bfc8df27b5ec991",
                sha256={
                    "encoder": "b389910b27261d4999bd41c164bfa0334f76b3bc9fd3d890527b6f07fa1bfb94",
                    "classifier": "3c06934244a4763a7411d9dceb002ba2d5c84d1bb7f7d66aa64acd5653314454",
                    "tokenizer": "c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a",
                },
                verified_at="2026-10-19",
                latency_ms_p50=353.0,
                parity={
                    "baseline": "mininvox int8 build",
                    "cases": 15,
                    "accuracy": 0.6,
                    "note": "same 9/15 routing accuracy as the local int8 build; per-case agreement not recorded",
                },
            ),
            Variant(
                name="fp32",
                repo="jugaadsrl/gliner2.5-multi-v1-onnx",
                files={
                    "encoder": "fp32_25/encoder_fp32.onnx",
                    "classifier": "fp32_25/classifier_fp32.onnx",
                    "tokenizer": "fp32_25/tokenizer.json",
                },
                quant="fp32",
                size_mb=1131.9,
                role="quality",
                revision="3de2c11f55853b7919f985a59bfc8df27b5ec991",
                sha256={
                    "encoder": "cba26576eef7e14eba87f3485395d5b24e5047f819c859a9d667a63915ed404f",
                    "classifier": "3c06934244a4763a7411d9dceb002ba2d5c84d1bb7f7d66aa64acd5653314454",
                    "tokenizer": "c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a",
                },
            ),
        ),
    ),
    CatalogModel(
        id="gliner2.5-decide",
        name="GLiNER2.5-Decide",
        adapter="gliner2-decide",
        license="apache-2.0",
        params="340M",
        architecture="DeBERTa-v3-large",
        status="m0",
        capabilities=Capabilities(languages=("en",)),
        notes="Fused ONNX export verified on CPU: refund example → refund_request 0.944; "
              "flight change → seat_change 0.593 (change second, 0.334); the sentiment example "
              "resolves positive (the card's potential output said mixed — documented, not "
              "hidden). English-only; q4f16 build; 912 ms/decision.",
        variants=(
            Variant(
                name="q4f16",
                repo="onnx-community/GLiNER2.5-Decide-ONNX",
                files={
                    "model": "onnx/model_q4f16.onnx",
                    "tokenizer": "tokenizer.json",
                },
                extra_files=("onnx/model_q4f16.onnx_data",),
                quant="q4/fp16",
                size_mb=523.5,
                role="default",
                revision="18271032588167fe9a3fbb8c5a4900b1231f8119",
                sha256={
                    "model": "93f3e0d4ed8bbd4858840f8a2e66028a70e86a482e1ff9822d2ac726381684f6",
                    "tokenizer": "3ad87d9ffe669147063e70850927dd2da90249e2acc5c8527f1eb65df467bcc8",
                },
                extra_sha256={
                    "onnx/model_q4f16.onnx_data": "df2b05dc97ff875e0d2b51ec21de0049b7b3e7feddaa5224d318dc79e66210e8",
                },
                verified_at="2026-10-19",
                latency_ms_p50=912.0,
                parity={
                    "baseline": "model card examples",
                    "cases": 2,
                    "note": "refund 0.944 matches the card; seat_change 0.593 vs card's change; sentiment positive vs card's mixed",
                },
            ),
            Variant(
                name="q4f16-mobile",
                repo="onnx-community/GLiNER2.5-Decide-mobile-ONNX",
                files={
                    "model": "onnx/model_q4f16.onnx",
                    "tokenizer": "tokenizer.json",
                },
                extra_files=("onnx/model_q4f16.onnx_data",),
                quant="q4/fp16",
                size_mb=345.3,
                role="edge",
                revision="880d1921d315b44648c9f6c6fb6ea0b87dea2b62",
                sha256={
                    "model": "99a4e4c57fb15095a7e0aada14303d3d4f4ae0c3ce09c7b456a444bc2aff0dc2",
                    "tokenizer": "3ad87d9ffe669147063e70850927dd2da90249e2acc5c8527f1eb65df467bcc8",
                },
                extra_sha256={
                    "onnx/model_q4f16.onnx_data": "602b28f32ad602d84355de99deb3dcd549386a7ef3b8ab9c3bc4e9911e918974",
                },
                verified_at="2026-12-11",
                latency_ms_p50=735.4,
                parity={
                    "baseline": "GLiNER2.5-Decide q4f16 (original)",
                    "cases": 42,
                    "max_probability_delta": 0.028,
                    "note": "mobile export quantizes the embedding lookup; no tensor above ~70 MB",
                },
            ),
        ),
    ),
    CatalogModel(
        id="laya",
        name="Laya (English)",
        adapter="laya",
        license="apache-2.0",
        params="421M",
        architecture="ModernBERT-large",
        status="m0",
        capabilities=Capabilities(languages=("en",), max_context_tokens=1024),
        notes="English checkpoint. Split q8 export verified: billing 0.9612 vs torch 0.9598, "
              "urgent 0.056 vs 0.061, tone 1.025 vs 1.026 (within the export's stated "
              "≤0.0158 probability shift); 514 ms/decision on CPU.",
        variants=(
            Variant(
                name="q8",
                repo="nvkudva/laya-onnx-q8",
                files={
                    "encoder": "v1/encoder_q8.onnx",
                    "head": "v1/head_q8.onnx",
                    "tokenizer": "v1/tokenizer.json",
                    "config": "v1/rl_agent_config.json",
                },
                extra_files=("v1/encoder_q8.onnx.data", "v1/head_q8.onnx.data"),
                quant="int8",
                size_mb=527.9,
                role="default",
                revision="cccc9a01e06189cbb1c153a51ea32642102e306d",
                sha256={
                    "encoder": "5267b578a536bf12808ec84c1f354e87efd150d3c38d44099ef3dd29c5f43124",
                    "head": "e86c14c89a18b14f6115a7ccbfd039fce7ff97178fa0c07c14af936690a1f688",
                    "tokenizer": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                    "config": "ae287b56bbcf5f8c4f4541ae9dfd00c914c4c48b940b8398c3058af37ba92bbd",
                },
                extra_sha256={
                    "v1/encoder_q8.onnx.data": "6375a3ae8f3ebfa4ca196e813fc7bdaf2e8ad8cf709218ef844ae8814dfffc59",
                    "v1/head_q8.onnx.data": "cfdf7c199378b07758c69f58935871cf517c97c29914328d4b11fcfbe50b7f8b",
                },
                verified_at="2026-10-19",
                latency_ms_p50=514.0,
                parity={
                    "baseline": "torch convaiinnovations/laya",
                    "cases": 3,
                    "max_probability_delta": 0.005,
                    "choices_match": True,
                },
            ),
        ),
    ),
    CatalogModel(
        id="julia-1",
        name="Julia 1",
        adapter="julia",
        license="apache-2.0",
        params="141M",
        architecture="mmBERT-small",
        languages="52 locales",
        status="m0",
        capabilities=Capabilities(languages=("mul",), max_context_tokens=1024),
        notes="Official ONNX export verified: 100/100 argmax parity against the published "
              "PyTorch logits, max absolute logit error 8.5e-05; 329 ms/decision on CPU.",
        variants=(
            Variant(
                name="fp32",
                repo="SupersonicLabs/Julia-1-ONNX",
                files={
                    "model": "model.onnx",
                    "tokenizer": "tokenizer.json",
                },
                extra_files=("model.onnx.data",),
                quant="fp32",
                size_mb=618.2,
                role="default",
                revision="82a2fadf8fccfccdc5fd4e1009ba8f1a265eb7a8",
                sha256={
                    "model": "97141d0cfb1da6204e9f8f24d581af72eaeb82cda21149d83eaa6df7160fbcd9",
                    "tokenizer": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
                },
                extra_sha256={
                    "model.onnx.data": "fd915be810d7ebfb80fb05a48dd33c9484d17ae1b6bcb9e1f544cbaaa913ded1",
                },
                verified_at="2026-10-19",
                latency_ms_p50=329.0,
                parity={
                    "baseline": "pytorch logits (official parity-cases)",
                    "cases": 100,
                    "top1": 1.0,
                    "max_abs_logit_error": 8.5e-05,
                },
            ),
        ),
    ),
    CatalogModel(
        id="opendecider-nano",
        name="OpenDecider nano",
        adapter="opendecider",
        license="apache-2.0",
        params="395M",
        architecture="Ettin encoder 400M",
        status="m0",
        capabilities=Capabilities(languages=("en",), max_context_tokens=2048),
        notes="Official ONNX build. Prompt/readout ported from the pinned packaging code "
              "(nano_ids + softmax over [MASK]); runs on CPU: billing 0.907, urgent 0.572, "
              "tone 1.235, 530 ms/decision. The official benchmark inputs are hashed, so no "
              "per-case torch parity is possible.",
        variants=(
            Variant(
                name="q8f16",
                repo="manjunathshiva/opendecider-nano-ONNX",
                files={
                    "model": "onnx/model_q8f16.onnx",
                    "tokenizer": "tokenizer.web.json",
                    "config": "opendecider.json",
                },
                quant="int8/fp16",
                size_mb=468.8,
                role="default",
                revision="5137ae7b4f1cf8c55f1d05d3f5cdd3694d92da3e",
                sha256={
                    "model": "80436dbed1a284548b5e6c3975bb26df81fb493fc4e64629e5a6ef490bf0e0ae",
                    "tokenizer": "fd4146f0082d98fd1fc03bf41349f4d1eed478987ce9a64addc1654dfcad14ee",
                    "config": "28eea9d70afba02740fdd871b148004437cd4f8c31b416776bb864d7895cf83f",
                },
                verified_at="2026-10-19",
                latency_ms_p50=530.0,
                parity={
                    "baseline": "pinned packaging code",
                    "cases": 0,
                    "note": "official benchmark inputs are hashed; prompt/readout ported from the pinned code",
                },
            ),
            Variant(
                name="fp16",
                repo="manjunathshiva/opendecider-nano-ONNX",
                files={
                    "model": "onnx/model_fp16.onnx",
                    "tokenizer": "tokenizer.web.json",
                    "config": "opendecider.json",
                },
                quant="fp16",
                size_mb=791.9,
                role="quality",
                revision="5137ae7b4f1cf8c55f1d05d3f5cdd3694d92da3e",
                sha256={
                    "model": "ce3b92ed327c394570123867d48a73383e748b015c08ca5b735670d6601ab44c",
                    "tokenizer": "fd4146f0082d98fd1fc03bf41349f4d1eed478987ce9a64addc1654dfcad14ee",
                    "config": "28eea9d70afba02740fdd871b148004437cd4f8c31b416776bb864d7895cf83f",
                },
            ),
        ),
    ),
    CatalogModel(
        id="laya-multilingual",
        name="Laya multilingual",
        adapter="laya",
        license="apache-2.0",
        params="322M",
        architecture="mmBERT-base",
        languages="multi",
        status="m0",
        capabilities=Capabilities(languages=("multi",), max_context_tokens=1024),
        notes="Multilingual Laya decision model (100+ languages) exported as one fused "
              "ONNX graph by onnx-community; the graph contains encoder and decision head.",
        variants=(
            Variant(
                name="fp16",
                repo="onnx-community/laya-multilingual-ONNX",
                files={
                    "model": "onnx/model_fp16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="fp16",
                size_mb=681.8,
                role="default",
                revision="46b77bbf5642fec5f14e540570228a8cbe8ab81f",
                extra_files=("onnx/model_fp16.onnx_data",),
                sha256={
                    "model": "81f641e21289ddb2cd8ac774c1cddebfdb0fa7e4b183e49ad476d2faee46d98a",
                    "tokenizer": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
                    "config": "cc32109b1fded91ec6734127ffb1827f80cdcf8ffdd4eeda75a1b0f4d3687dcc",
                },
                extra_sha256={
                    "onnx/model_fp16.onnx_data": "3c9eb52f5f795f76d7a681197228131fac7e92c3e5a4c90b68ec4065699ee4cf",
                },
                verified_at="2026-10-21",
                latency_ms_p50=37.4,
                parity={
                    "baseline": "upstream ONNX vs PyTorch (model card)",
                    "max_probability_delta": 0.035,
                    "note": "upstream reports fp32 max |dp| 1e-4 and fp16 0.035; local fp16/fp32 agree on answers",
                },
            ),
            Variant(
                name="fp32",
                repo="onnx-community/laya-multilingual-ONNX",
                files={
                    "model": "onnx/model.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="fp32",
                size_mb=1325.6,
                role="quality",
                revision="46b77bbf5642fec5f14e540570228a8cbe8ab81f",
                extra_files=("onnx/model.onnx_data",),
                sha256={
                    "model": "22461d988f675dd6c2b89ff8feb9ed7ffcf7e37854e5ed512f8b275178cf2f9f",
                    "tokenizer": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
                    "config": "cc32109b1fded91ec6734127ffb1827f80cdcf8ffdd4eeda75a1b0f4d3687dcc",
                },
                extra_sha256={
                    "onnx/model.onnx_data": "f01238e183ace77661282e4eb2dd9b872c7044cb9678f904cf409e6cc1146d09",
                },
                verified_at="2026-10-21",
                latency_ms_p50=34.1,
            ),
        ),
    ),
    CatalogModel(
        id="laya-typed-decisions",
        name="Laya Typed-Decisions",
        adapter="laya",
        license="apache-2.0",
        params="421M",
        architecture="ModernBERT-large + decision head",
        languages="en",
        status="m0",
        capabilities=Capabilities(languages=("en",), max_context_tokens=1024),
        notes="Laya fine-tune for four operational workflows: agent-trace observability, "
              "customer service, invoice processing and security incidents. Specialist, "
              "English-only; 0.766 on typed-decisions, ECE 0.213 (over-confident).",
        variants=(
            Variant(
                name="fp16",
                repo="onnx-community/laya-typed-decisions-ONNX",
                files={
                    "model": "onnx/model_fp16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_fp16.onnx_data",),
                quant="fp16",
                size_mb=803.6,
                role="default",
                revision="79c441b22da79eb3727bb01e8452e29a32cfa548",
                sha256={
                    "model": "94c25ed9a1ebe3f13b85bdbd54cd20ed407fb1993e3993f3deda1bc5662b8ae1",
                    "tokenizer": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                    "config": "17276af4594edd2528024d1a23de7905e789f8befe659a47e337aa4ce144a226",
                },
                extra_sha256={
                    "onnx/model_fp16.onnx_data": "2565dd3a00465c5c615502894176cdb96a528ad66256dd8d08eb0af3a0f73582",
                },
                verified_at="2026-12-11",
                latency_ms_p50=130.5,
                parity={
                    "baseline": "PyTorch fp32 (onnx-community card)",
                    "max_probability_delta": 0.006,
                    "note": "card: fp16 76.8% and fp32 76.8% on typed-decisions; "
                            "local billing/urgency/refund fixture matches the expected shape",
                },
            ),
            Variant(
                name="fp32",
                repo="onnx-community/laya-typed-decisions-ONNX",
                files={
                    "model": "onnx/model.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model.onnx_data",),
                quant="fp32",
                size_mb=1607.1,
                role="quality",
                revision="79c441b22da79eb3727bb01e8452e29a32cfa548",
                sha256={
                    "model": "08a09f491df9efe9d5cbc96d8c5f22a3369951b58c9c64b568db588ab66c21d4",
                    "tokenizer": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                    "config": "17276af4594edd2528024d1a23de7905e789f8befe659a47e337aa4ce144a226",
                },
                extra_sha256={
                    "onnx/model.onnx_data": "92778ebb6a278de5a7041b8a2f9449a05172264d99d8cf471a878ec50ae04741",
                },
                verified_at="2026-12-11",
            ),
        ),
    ),
    CatalogModel(
        id="open-jev-deberta-v3-large",
        name="Open-Jev DeBERTa v3 large",
        adapter="open-jev",
        license="apache-2.0",
        params="435M",
        architecture="DeBERTa-v3-large + span head",
        languages="en",
        status="m0",
        capabilities=Capabilities(languages=("en",), max_context_tokens=512),
        notes="Open, Jev-shaped typed-decision model: one state plus typed questions in "
              "one DeBERTa sequence, with a calibrated span-pooling readout.",
        variants=(
            Variant(
                name="q4f16",
                repo="onnx-community/open-jev-deberta-v3-large-ONNX",
                files={
                    "model": "onnx/model_q4f16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="q4/fp16",
                size_mb=357.0,
                role="edge",
                revision="7c79f25b5ac496089f448a969c801872ad59d31c",
                extra_files=("onnx/model_q4f16.onnx_data",),
                sha256={
                    "model": "f9f014e96682fa0a9ac3c7b3b41786f58a2996dbff890b8ed18eed3869cc495d",
                    "tokenizer": "cd119378b0160677b7a1e561ba29ada83918c1d420b326516a585382e83d9d39",
                    "config": "2ec35432332ee6b5880509eefe44e6279fd9d3543f6ba96098119ffe0b0c2d5e",
                },
                extra_sha256={
                    "onnx/model_q4f16.onnx_data": "89bd9c644c621e3d79fbd1de6bb03e622c38e1dd42e11ab8acece8a236c3481f",
                },
                verified_at="2026-10-21",
                latency_ms_p50=219.4,
                parity={
                    "baseline": "upstream public validation + local variant check",
                    "in_domain_accuracy": 0.854,
                    "ood_accuracy": 0.690,
                    "note": "upstream measured; local fp16/fp32 agree on published example",
                },
            ),
            Variant(
                name="fp16",
                repo="onnx-community/open-jev-deberta-v3-large-ONNX",
                files={
                    "model": "onnx/model_fp16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="fp16",
                size_mb=883.5,
                role="default",
                revision="7c79f25b5ac496089f448a969c801872ad59d31c",
                extra_files=("onnx/model_fp16.onnx_data",),
                sha256={
                    "model": "2fd22c68fef1c74ac8d4541ea4cbcfbd38553c15552a7bd0a09280c196662e9b",
                    "tokenizer": "cd119378b0160677b7a1e561ba29ada83918c1d420b326516a585382e83d9d39",
                    "config": "2ec35432332ee6b5880509eefe44e6279fd9d3543f6ba96098119ffe0b0c2d5e",
                },
                extra_sha256={
                    "onnx/model_fp16.onnx_data": "f5cc34a4e6cc82483fbaa8bac85f38b008758b13c4dfbb2ac1b637a92da3fd14",
                },
                verified_at="2026-10-21",
                latency_ms_p50=241.2,
                parity={
                    "baseline": "upstream open-jev validation (public gold labels)",
                    "in_domain_accuracy": 0.854,
                    "ood_accuracy": 0.690,
                    "note": "local fp16 matches fp32 on the published example; q4 variants are edge builds",
                },
            ),
            Variant(
                name="q4",
                repo="onnx-community/open-jev-deberta-v3-large-ONNX",
                files={
                    "model": "onnx/model_q4.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="q4",
                size_mb=486.7,
                role="edge",
                revision="7c79f25b5ac496089f448a969c801872ad59d31c",
                extra_files=("onnx/model_q4.onnx_data",),
                sha256={
                    "model": "5be15f8076cc2c16d76fb2e9c8703a0d7d355950422ce47e8dae072ce9ca3b8e",
                    "tokenizer": "cd119378b0160677b7a1e561ba29ada83918c1d420b326516a585382e83d9d39",
                    "config": "2ec35432332ee6b5880509eefe44e6279fd9d3543f6ba96098119ffe0b0c2d5e",
                },
                extra_sha256={
                    "onnx/model_q4.onnx_data": "886cf56af0dd14b6938415af724eb48e5a5d5db3c728c05b50702585c0ea29ab",
                },
                verified_at="2026-10-21",
                latency_ms_p50=56.0,
            ),
            Variant(
                name="fp32",
                repo="onnx-community/open-jev-deberta-v3-large-ONNX",
                files={
                    "model": "onnx/model.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="fp32",
                size_mb=1757.9,
                role="quality",
                revision="7c79f25b5ac496089f448a969c801872ad59d31c",
                extra_files=("onnx/model.onnx_data", "onnx/model.onnx_data_1"),
                sha256={
                    "model": "ceaa072f23425cbc6ed0234453499f4de4bd7beee43499ea984db4eb67409621",
                    "tokenizer": "cd119378b0160677b7a1e561ba29ada83918c1d420b326516a585382e83d9d39",
                    "config": "2ec35432332ee6b5880509eefe44e6279fd9d3543f6ba96098119ffe0b0c2d5e",
                },
                extra_sha256={
                    "onnx/model.onnx_data": "73b7b54307a768c9b2afaf1da70b7be3ff7b9da72cbbdfc1d2d32b27f08d4f55",
                    "onnx/model.onnx_data_1": "a15119f55a8e90de0194a23675817fc63605bbfa209a6f1175e0368e396c97a2",
                },
                verified_at="2026-10-21",
                latency_ms_p50=78.2,
            ),
        ),
    ),
    CatalogModel(
        id="strands-decider-2b",
        name="Strands Decider 2B",
        adapter="strands-decider",
        license="apache-2.0",
        params="2B",
        architecture="Qwen3.5-2B + pointer head",
        languages="multi",
        status="m0",
        capabilities=Capabilities(languages=("multi",), max_context_tokens=4096),
        notes="Qwen3.5-2B decision model with a pointer readout: state once, one prompt "
              "per typed question, logits over the numbered options.",
        variants=(
            Variant(
                name="q4f16",
                repo="onnx-community/strands-decider-2B-hobson-v19-ONNX",
                files={
                    "model": "onnx/model_q4f16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="q4/fp16",
                size_mb=1113.6,
                role="default",
                revision="31a83e0244b26d939ae33f87189d6c8204003e53",
                extra_files=("onnx/model_q4f16.onnx_data",),
                sha256={
                    "model": "8ee20666f274ebb3774bc98e0026f3bab9cffd3796440c73d7700169e756b68a",
                    "tokenizer": "a2cdd2e108566b09079afa8d266e9e65e7c280f27b771218237a06de5ba9cd86",
                    "config": "707931b0fef6a8581964f6dc5f6ae97ba8cab078cfb5c9cfff958272e8146343",
                },
                extra_sha256={
                    "onnx/model_q4f16.onnx_data": "d442842f1c5db3dd5b84ac35f683b408a1330075dae6f8f51dcdc5154b64f920",
                },
                verified_at="2026-10-21",
                latency_ms_p50=719.3,
                parity={
                    "baseline": "v19 reference fixture (upstream)",
                    "cases": 3,
                    "max_probability_delta": 0.018,
                    "note": "local q4f16 matches the published fixture answers; q8 is closer in some probabilities",
                },
            ),
            Variant(
                name="q8",
                repo="onnx-community/strands-decider-2B-hobson-v19-ONNX",
                files={
                    "model": "onnx/model_quantized.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="int8",
                size_mb=1821.4,
                role="quality",
                revision="31a83e0244b26d939ae33f87189d6c8204003e53",
                extra_files=("onnx/model_quantized.onnx_data",),
                sha256={
                    "model": "d156ecf442aaceccd891864b709a7acbea558e382fb1253a7eb8e53c48f46b23",
                    "tokenizer": "a2cdd2e108566b09079afa8d266e9e65e7c280f27b771218237a06de5ba9cd86",
                    "config": "707931b0fef6a8581964f6dc5f6ae97ba8cab078cfb5c9cfff958272e8146343",
                },
                extra_sha256={
                    "onnx/model_quantized.onnx_data": "0b92e9b7ff19b21c478ae056af397addd0f674180637b4850967fbe8849b21cf",
                },
                verified_at="2026-10-21",
                latency_ms_p50=1467.2,
            ),
        ),
    ),
    CatalogModel(
        id="decision-2.0-sol-2b",
        name="Decision 2.0 Sol 2B",
        adapter="decision2",
        license="apache-2.0",
        params="1.88B",
        architecture="Qwen3.5-2B + candidate head",
        languages="en",
        status="m0",
        capabilities=Capabilities(languages=("en",), max_context_tokens=16384),
        notes="vLLM Semantic Router Decision 2.0 model: one prompt per question, "
              "CandidateHead score at each option endpoint, choice/noul/score, 16k "
              "context. q4f16 is the default size build; q8 is the quality build.",
        variants=(
            Variant(
                name="q4f16",
                repo="onnx-community/Decision-2.0-Sol-2B-ONNX",
                files={
                    "model": "onnx/model_q4f16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_q4f16.onnx_data",),
                quant="q4/fp16",
                size_mb=1047.0,
                role="default",
                revision="5b3478e05ce3ddc63bcffb6c4915c5ad35d8ff18",
                sha256={
                    "model": "fa10c540385eb8df0199e6b4a4614a89b6537f7d3ddd90644e7948ae43728d74",
                    "tokenizer": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
                    "config": "27f07619b5cd85b2518a1a2bdbb01c96386584586fda21b7003fbc72ed70f3f1",
                },
                extra_sha256={
                    "onnx/model_q4f16.onnx_data": "0b711f5fe3c47ff1bde71b005ce34d1accb1c9c504fbd0e9254bffecc8fad40b",
                },
                verified_at="2026-12-11",
                latency_ms_p50=704.0,
                parity={
                    "baseline": "Decision 2.0 Sol 2B q8 ONNX",
                    "cases": 3,
                    "max_probability_delta": 0.0366,
                    "note": "q4f16 vs q8 on the routing/receipt/urgency fixture; "
                            "top choice and score level unchanged; q8 is the quality build",
                },
            ),
            Variant(
                name="q8",
                repo="onnx-community/Decision-2.0-Sol-2B-ONNX",
                files={
                    "model": "onnx/model_quantized.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_quantized.onnx_data",),
                quant="int8",
                size_mb=1721.5,
                role="quality",
                revision="5b3478e05ce3ddc63bcffb6c4915c5ad35d8ff18",
                sha256={
                    "model": "bd5962b894fcba28e0837bf4d0186c47c3ce0b55e74968a626006bda90e00f29",
                    "tokenizer": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
                    "config": "27f07619b5cd85b2518a1a2bdbb01c96386584586fda21b7003fbc72ed70f3f1",
                },
                extra_sha256={
                    "onnx/model_quantized.onnx_data": "11f1e587daf6515d759e9557eebf1c21269c0051bfb13d9432ca017fdad11feb",
                },
                verified_at="2026-12-11",
                latency_ms_p50=4794.6,
                parity={
                    "baseline": "PyTorch reference (onnx-community card)",
                    "cases": 11,
                    "max_probability_delta": 0.017,
                    "top1_changed": 0,
                    "note": "card: 2/30 typed-decisions questions were near-ties; "
                            "local q8 CPU latency is 4.8 s on this machine",
                },
            ),
        ),
    ),
    CatalogModel(
        id="decision-2.0-eos-0.8b",
        name="Decision 2.0 Eos 0.8B",
        adapter="decision2",
        license="apache-2.0",
        params="0.75B",
        architecture="Qwen3.5-0.8B + candidate head",
        languages="en",
        status="m0",
        capabilities=Capabilities(languages=("en",), max_context_tokens=16384),
        notes="The 0.8B Decision 2.0 model: same segmented prompt and CandidateHead "
              "readout as Sol, choice/noul/score, 16k context. q8 is the default "
              "quality build; q4f16 is the edge build and shifts score probabilities.",
        variants=(
            Variant(
                name="q8",
                repo="onnx-community/Decision-2.0-Eos-0.8B-ONNX",
                files={
                    "model": "onnx/model_quantized.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_quantized.onnx_data",),
                quant="int8",
                size_mb=697.1,
                role="default",
                revision="6369be38417edb4e1169ad6c42e2b3b848ad7807",
                sha256={
                    "model": "113e5981ce1ab913388f585b3edf4eb3a9d490829f4ee5a5de2843bb73b31779",
                    "tokenizer": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
                    "config": "4c178792c64c56726ad846f17f8b9b0a044eb109dc373878b3f6c137d311b9a5",
                },
                extra_sha256={
                    "onnx/model_quantized.onnx_data": "7762919ced5afbbb42f383afc23ae88ee6e75018792065b2b0e720d8c190aa51",
                },
                verified_at="2026-12-11",
                latency_ms_p50=612.1,
                parity={
                    "baseline": "PyTorch reference (onnx-community card)",
                    "cases": 11,
                    "max_probability_delta": 0.032,
                    "top1_changed": 0,
                    "note": "card: 0.050 max on 30 typed-decisions questions; "
                            "local one-question smoke p50 is 603.5 ms",
                },
            ),
            Variant(
                name="q4f16",
                repo="onnx-community/Decision-2.0-Eos-0.8B-ONNX",
                files={
                    "model": "onnx/model_q4f16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_q4f16.onnx_data",),
                quant="q4/fp16",
                size_mb=440.5,
                role="edge",
                revision="6369be38417edb4e1169ad6c42e2b3b848ad7807",
                sha256={
                    "model": "00f5f93d6d26d89c89e84abecbba393cfbd7dd6785823ae7d2f12e39b5ad96ac",
                    "tokenizer": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
                    "config": "4c178792c64c56726ad846f17f8b9b0a044eb109dc373878b3f6c137d311b9a5",
                },
                extra_sha256={
                    "onnx/model_q4f16.onnx_data": "d1a21bf1c95aec97bb3a544b739bf00d0a30ebabd6ec357828467a1692e0cbf4",
                },
                verified_at="2026-12-11",
                latency_ms_p50=407.4,
                parity={
                    "baseline": "PyTorch reference (onnx-community card)",
                    "cases": 11,
                    "max_probability_delta": 0.104,
                    "top1_changed": 0,
                    "note": "local q4f16 vs q8 differs up to 0.113 on the score "
                            "distribution; choice/noul stay within 0.001. Use q8 "
                            "when score probabilities matter.",
                },
            ),
        ),
    ),
    CatalogModel(
        id="decisiontune-1.0",
        name="DecisionTune 1.0",
        adapter="decision-tune",
        license="apache-2.0",
        params="395M",
        architecture="ModernBERT-large + linear head",
        languages="en",
        status="m0",
        capabilities=Capabilities(
            question_types=("choice", "noul"),
            max_context_tokens=8192,
            languages=("en",),
        ),
        notes="395M English decision model: one sequence per question, a linear head "
              "scores the [MASK] markers, choice and yes/no only. 8,192-token context; "
              "ONNX fp32 is the only public build (no quantized ONNX).",
        variants=(
            Variant(
                name="fp32",
                repo="decision-tune/decisiontune-1.0",
                files={
                    "model": "onnx/model.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="fp32",
                size_mb=1506.7,
                role="default",
                revision="fc8bed9a4f8e0f64f2769e761e036b2ae555f78d",
                sha256={
                    "model": "cb78a8217d627fd7b17335c5d849184bd470d9c3d4dbc0537de7831162bd4c94",
                    "tokenizer": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                    "config": "de3aa35c31c0b6a7e1eed42c7f6195d20f6092c9846b1447888e42f914809890",
                },
                verified_at="2026-12-11",
                latency_ms_p50=104.7,
                parity={
                    "baseline": "PyTorch reference (card, 50-row parity)",
                    "cases": 50,
                    "top1": 1.0,
                    "note": "local 'order arrived broken' example: shipping 0.712, "
                            "tech 0.209, billing 0.079; no quantized ONNX is published",
                },
            ),
        ),
    ),
    CatalogModel(
        id="frida-decisions",
        name="FRIDA-Decisions",
        adapter="frida",
        license="mit",
        params="823M",
        architecture="T5 encoder + scalar head",
        languages="ru/en",
        status="m0",
        capabilities=Capabilities(
            languages=("ru", "en"),
            max_context_tokens=512,
        ),
        notes="Russian/English T5 encoder with packed rows: state once, every option "
              "of every question in one pass, choice/noul/score. The int8 CPU build is "
              "the only public ONNX; ranking is not projected onto the core vocabulary.",
        variants=(
            Variant(
                name="int8",
                repo="ai-forever/FRIDA-Decisions",
                files={
                    "model": "onnx/model_int8_pertoken.onnx",
                    "tokenizer": "tokenizer.json",
                    "decisions_config": "decisions_config.json",
                },
                quant="int8",
                size_mb=1199.0,
                role="default",
                revision="e8fc105679af2ab44e4c2e52b65d29db58166083",
                sha256={
                    "model": "09e17f504d100551108d2af96f20d0e8a5b4ee656bf39e18dd092d0115694124",
                    "tokenizer": "4b815f794fc12229913719f4c0223d7f34b2571f6276b3e1758c17827798b826",
                    "decisions_config": "e1131829a3023b17a9ea2a9df7be1ca2eb04d52ad5352c6314e156c9aedf164a",
                },
                verified_at="2026-12-11",
                latency_ms_p50=467.3,
                parity={
                    "baseline": "PyTorch bf16 FRIDA-Decisions (card)",
                    "cases": 735,
                    "accuracy": 0.891,
                    "gpu_accuracy": 0.893,
                    "top1_agreement": 0.9878,
                    "note": "local ONNX output matches the official OnnxJudge exactly "
                            "on the Russian fixture; 726/735 card decisions agree with bf16",
                },
            ),
        ),
    ),
    CatalogModel(
        id="kivok-0.3b",
        name="Kivok 0.3B",
        adapter="laya",
        license="apache-2.0",
        params="0.3B",
        architecture="mmBERT-base + Laya decision head",
        languages="ru/en",
        status="m0",
        capabilities=Capabilities(languages=("ru", "en"), max_context_tokens=1024),
        notes="Russian/English Laya fine-tune for support routing, skill selection, "
              "spam and prompt-injection checks. Fused ONNX export verified: fp32 "
              "against PyTorch max |dlogit| 8.2e-6, fp16 against fp32 max |dp| 1.4e-4. "
              "Dynamic int8 was tested and rejected (0.15 probability shift).",
        variants=(
            Variant(
                name="fp16",
                repo="gia-uh/kivok-0.3b-ONNX",
                files={
                    "model": "onnx/model_fp16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_fp16.onnx_data",),
                quant="fp16",
                size_mb=679.2,
                role="default",
                revision="332363c895fab86af455cd581db80b2c95d3b845",
                sha256={
                    "model": "b1eb0d679744c2e4d049a602e169820b86999486b9cc08f52c0855fe23c5f46f",
                    "tokenizer": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
                    "config": "9b1a927d305ade72677e84eec7e497cad74d153a34f5baf7640f5dcfb12feba0",
                },
                extra_sha256={
                    "onnx/model_fp16.onnx_data": "d22f677524c61b527dcd35e7cd76eb9de385ab0d48fe65cdc4344ecedf372d02",
                },
                verified_at="2026-12-11",
                latency_ms_p50=64.2,
                parity={
                    "baseline": "Kivok 0.3B PyTorch fp32",
                    "cases": 4,
                    "max_logit_delta": 8.2e-6,
                    "max_probability_delta": 1.4e-4,
                    "choices_match": True,
                    "note": "fp32 ONNX vs PyTorch, then fp16 vs fp32",
                },
            ),
            Variant(
                name="fp32",
                repo="gia-uh/kivok-0.3b-ONNX",
                files={
                    "model": "onnx/model.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model.onnx_data",),
                quant="fp32",
                size_mb=1322.8,
                role="quality",
                revision="332363c895fab86af455cd581db80b2c95d3b845",
                sha256={
                    "model": "0d91ca707531c72c3d06bce1fb6dfa62e7e2f39bdd09b950c2b85bf73812e0a5",
                    "tokenizer": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
                    "config": "9b1a927d305ade72677e84eec7e497cad74d153a34f5baf7640f5dcfb12feba0",
                },
                extra_sha256={
                    "onnx/model.onnx_data": "a6b074f9ce9513018b57d9f44d3ec6752d6bc771d0b74b973a3e9c77ba0e2c0b",
                },
                verified_at="2026-12-11",
                latency_ms_p50=58.0,
                parity={
                    "baseline": "Kivok 0.3B PyTorch fp32",
                    "cases": 4,
                    "max_logit_delta": 8.2e-6,
                    "choices_match": True,
                },
            ),
        ),
    ),
    CatalogModel(
        id="gliner2.5-multi-decide",
        name="GLiNER2.5 multi-Decide",
        adapter="gliner2-decide",
        license="apache-2.0",
        params="287M",
        architecture="mDeBERTa-v3-base + classifier",
        languages="multi",
        status="m0",
        capabilities=Capabilities(languages=("multi",), max_context_tokens=512),
        notes="Multilingual GLiNER2.5 classification fine-tune: one encoder pass, "
              "one logit per label. fp16 575 MB, 103 ms/decision; top-1 matched "
              "PyTorch classify_text on 5/5 real requests, fp16 vs fp32 max |dp| "
              "2.4e-4. Source card: 56.7% exact match on fast-decisions.",
        variants=(
            Variant(
                name="fp16",
                repo="gia-uh/gliner2.5-multi-decide-ONNX",
                files={
                    "model": "onnx/model_fp16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_fp16.onnx.data",),
                quant="fp16",
                size_mb=574.8,
                role="default",
                revision="9c486ff0f36f25ff216fd5f1b6046056c2fbc8ec",
                sha256={
                    "model": "2c9c0a0546531637964209cd574b9753050023b9f49d2a9ac5e1fc469688d1e9",
                    "tokenizer": "c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a",
                    "config": "24dbc785323a962fc73cef7206c85cd9d8639334e406c8a2c5794c1e28a2ea00",
                },
                extra_sha256={
                    "onnx/model_fp16.onnx.data": "c5ab037f66b710edcb411773e5ce2a682caa8bc8ed9f9a7e0d20f25e7d09a1f3",
                },
                verified_at="2026-12-11",
                latency_ms_p50=106.1,
                parity={
                    "baseline": "PyTorch AutoExtractor.classify_text",
                    "cases": 5,
                    "top1_agreement": 1.0,
                    "max_probability_delta": 2.4e-4,
                    "note": "English support, banking, travel and sentiment plus a Spanish refund",
                },
            ),
        ),
    ),
    CatalogModel(
        id="vela3.1-pico-150m",
        name="Vela 3.1 pico 150M",
        adapter="vela3",
        license="apache-2.0",
        params="153M",
        architecture="UltraBERT-150M + cosine/MLP readout",
        languages="multi",
        status="m0",
        capabilities=Capabilities(
            question_types=("choice", "noul"),
            languages=("multi",),
            max_context_tokens=32768,
        ),
        notes="Smallest Vela 3.1: choice and yes/no decisions from the source's "
              "int8 encoder plus the exported decision head (220 MB, 69 ms), or one "
              "fused fp32 graph (615 MB, 98 ms). Int8 split matched PyTorch top-1 "
              "on 5/5 requests; largest probability move 0.178 on a Spanish case. "
              "The source's span and router adapters are not part of this export.",
        variants=(
            Variant(
                name="int8",
                repo="gia-uh/vela3.1-pico-150m-ONNX",
                files={
                    "encoder": "onnx/encoder_q8_xdown.onnx",
                    "head": "onnx/head.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="int8",
                size_mb=220.0,
                role="default",
                revision="0f7359543d0ec99c9abd61b1e4c2e600f425a9ef",
                sha256={
                    "encoder": "c6abb691c8660a244a1828f7fd9681fd7108054b0376d4d7136bcf869df65ace",
                    "head": "3199c4d30281b88ada5602a06fe3a0257f0a311130170d0b32cbc395b3b78f4d",
                    "tokenizer": "38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08",
                    "config": "0f85860e8f52c039619eb3e998a6e8bfcd9e1657d567953011c4d49071c76d7b",
                },
                verified_at="2026-12-11",
                latency_ms_p50=23.5,
                parity={
                    "baseline": "PyTorch DecisionEncoder.predict",
                    "cases": 5,
                    "top1_agreement": 1.0,
                    "max_probability_delta": 0.178,
                    "note": "largest move on a Spanish refund; English cases <= 0.047",
                },
            ),
            Variant(
                name="fp32",
                repo="gia-uh/vela3.1-pico-150m-ONNX",
                files={
                    "model": "onnx/model.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                quant="fp32",
                size_mb=615.4,
                role="quality",
                revision="0f7359543d0ec99c9abd61b1e4c2e600f425a9ef",
                sha256={
                    "model": "89d5097d9463ee91b5e778509fb424279af8bc004556a421ce4a83833c769990",
                    "tokenizer": "38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08",
                    "config": "0f85860e8f52c039619eb3e998a6e8bfcd9e1657d567953011c4d49071c76d7b",
                },
                verified_at="2026-12-11",
                latency_ms_p50=40.7,
                parity={
                    "baseline": "PyTorch DecisionEncoder.predict",
                    "cases": 1,
                    "max_logit_delta": 2.4e-6,
                    "choices_match": True,
                },
            ),
        ),
    ),
    CatalogModel(
        id="strands-decider-2b-v21",
        name="Strands Decider 2B v21",
        adapter="strands-decider",
        license="apache-2.0",
        params="2B",
        architecture="Qwen3.5-2B + LoRA + pointer head",
        languages="multi",
        status="m0",
        capabilities=Capabilities(languages=("multi",), max_context_tokens=4096),
        notes="Hobson v21 update of the Strands Decider: Qwen3.5-2B-Base, rank-16 LoRA "
              "and a pointer head. One prompt per question; choice/noul/score. "
              "Source card: 176/231 JevBench public at 4096, ECE 0.064. ONNX q4f16 "
              "matched PyTorch on 12/12 questions, worst |dp| 0.0751.",
        variants=(
            Variant(
                name="q4f16",
                repo="gia-uh/strands-decider-2b-hobson-v21-ONNX",
                files={
                    "model": "onnx/model_q4f16.onnx",
                    "tokenizer": "tokenizer.json",
                    "config": "config.json",
                },
                extra_files=("onnx/model_q4f16.onnx_data",),
                quant="q4/fp16",
                size_mb=1113.6,
                role="default",
                revision="4328ee846c1eb8e3e7929f10e9e1a074e2a0162f",
                sha256={
                    "model": "73d2036d2ce5a140b6e3f40ca4e4ebb63d109e1c9872ecfec9d1d426cc35ef66",
                    "tokenizer": "a2cdd2e108566b09079afa8d266e9e65e7c280f27b771218237a06de5ba9cd86",
                    "config": "576385f39709a0d584bd4a5848363f88fbdc82a05d1513fb4dff5dcfa08be115",
                },
                extra_sha256={
                    "onnx/model_q4f16.onnx_data": "380ab926721d454751b250bc4824a0d6aeacb2cacad679a8693f562ebdde7a39",
                },
                verified_at="2026-12-11",
                latency_ms_p50=714.4,
                parity={
                    "baseline": "PyTorch strands-decider v21 engine",
                    "cases": 12,
                    "top1_agreement": 1.0,
                    "max_probability_delta": 0.0751,
                    "note": "5 upstream fixture requests, 12 choice/noul/score questions",
                },
            ),
        ),
    ),
)

CATALOG_BY_ID: dict[str, CatalogModel] = {model.id: model for model in CATALOG}

#: Adapters that ship with the toolkit today.
IMPLEMENTED_ADAPTERS = frozenset(
    {
        "decision-tune",
        "decision2",
        "frida",
        "gliner2",
        "gliner2-decide",
        "julia",
        "laya",
        "opendecider",
        "open-jev",
        "strands-decider",
        "vela3",
    }
)


def get(model_id: str) -> CatalogModel | None:
    """Return the catalog entry for ``model_id`` (or ``None``)."""
    return CATALOG_BY_ID.get(model_id)


def parse_alias(model_id: str) -> tuple[str, str | None]:
    """Split a REST model alias ``catalog-id@variant``.

    Plain ids and non-catalog paths are returned unchanged. This is the
    standard-compatible way to select a quantization: the OpenAI/TypeSafe
    ``model`` field remains a single string; no non-standard ``variant`` body
    field is needed.
    """
    if "@" not in model_id:
        return model_id, None
    base, variant_name = model_id.rsplit("@", 1)
    model = get(base)
    if model is not None and any(variant.name == variant_name for variant in model.variants):
        return base, variant_name
    return model_id, None


def select_variant(model: CatalogModel, name: str | None = None) -> Variant:
    """Choose a variant by name, or the model's default."""
    if name is None:
        variant = model.default_variant
        if variant is None:
            raise ModelNotFoundError(
                f"{model.id!r} has no downloadable ONNX variant yet "
                f"(available today: {sorted(CATALOG_BY_ID)})"
            )
        return variant
    for variant in model.variants:
        if variant.name == name:
            return variant
    available = ", ".join(
        f"{variant.name} (default)" if variant.role == "default" else variant.name
        for variant in model.variants
    ) or "(none)"
    raise ModelNotFoundError(f"{model.id!r} has no variant {name!r}; available: {available}")


__all__ = [
    "CATALOG",
    "CATALOG_BY_ID",
    "IMPLEMENTED_ADAPTERS",
    "Capabilities",
    "CatalogModel",
    "ModelInfo",
    "Variant",
    "get",
    "parse_alias",
    "select_variant",
]
