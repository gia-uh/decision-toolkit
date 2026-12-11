"""The curated library: only runnable models, real variants, measured evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

from decision_toolkit import catalog
from decision_toolkit.errors import ModelNotFoundError

EXPECTED_IDS = {
    "decision-2.0-eos-0.8b",
    "decision-2.0-sol-2b",
    "decisiontune-1.0",
    "frida-decisions",
    "gliner2.5-multi",
    "gliner2.5-decide",
    "laya",
    "laya-typed-decisions",
    "julia-1",
    "opendecider-nano",
    "laya-multilingual",
    "open-jev-deberta-v3-large",
    "strands-decider-2b",
}


def test_catalog_contains_only_available_models():
    assert {model.id for model in catalog.CATALOG} == EXPECTED_IDS
    assert all(model.status == "m0" for model in catalog.CATALOG)


def test_ids_are_unique():
    ids = [model.id for model in catalog.CATALOG]
    assert len(ids) == len(set(ids))


def test_every_entry_has_adapter_and_license():
    for model in catalog.CATALOG:
        assert model.adapter, model.id
        assert model.license, model.id
        assert model.adapter in catalog.IMPLEMENTED_ADAPTERS, model.id


def test_variants_are_real_and_complete():
    for model in catalog.CATALOG:
        for variant in model.variants:
            assert "/" in variant.repo, (model.id, variant.name)
            assert variant.files, (model.id, variant.name)
            assert variant.quant, (model.id, variant.name)
            assert variant.size_mb > 0, (model.id, variant.name)
            assert variant.role in {"default", "quality", "edge"}, (model.id, variant.name)
            for role, path in variant.files.items():
                assert role and path and not path.startswith("/"), (model.id, variant.name)


def test_gliner2_multi_has_two_real_variants():
    model = catalog.get("gliner2.5-multi")
    assert {variant.name for variant in model.variants} == {"fp16", "fp32"}
    assert model.default_variant.name == "fp16"
    assert model.default_variant.quant == "fp16"


def test_laya_q8_variant_declares_split_files_and_external_data():
    model = catalog.get("laya")
    variant = model.default_variant
    assert variant.name == "q8"
    assert set(variant.files) == {"encoder", "head", "tokenizer", "config"}
    assert any(name.endswith(".onnx.data") for name in variant.extra_files)


def test_select_variant_by_name_and_default():
    model = catalog.get("gliner2.5-multi")
    assert catalog.select_variant(model).name == "fp16"
    assert catalog.select_variant(model, "fp32").quant == "fp32"
    with pytest.raises(ModelNotFoundError):
        catalog.select_variant(model, "q4")


def test_select_variant_without_variants_errors():
    model = catalog.CatalogModel(
        id="x", name="X", adapter="gliner2", license="apache-2.0",
        params="1", architecture="x",
    )
    with pytest.raises(ModelNotFoundError):
        catalog.select_variant(model)


def test_every_variant_is_pinned_and_hashed():
    for model in catalog.CATALOG:
        for variant in model.variants:
            assert variant.revision and len(variant.revision) == 40, (model.id, variant.name)
            assert set(variant.sha256) == set(variant.files), (model.id, variant.name)
            assert set(variant.extra_sha256) == set(variant.extra_files), (model.id, variant.name)
            for digest in [*variant.sha256.values(), *variant.extra_sha256.values()]:
                assert len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)


def test_m0_variants_have_measured_evidence():
    for model in catalog.CATALOG:
        for variant in model.variants:
            if variant.role != "default":
                continue
            assert variant.verified_at, (model.id, variant.name)
            assert variant.latency_ms_p50 is not None, (model.id, variant.name)
            assert variant.parity and variant.parity.get("baseline"), (model.id, variant.name)


def test_every_m0_model_has_a_card():
    for model in catalog.CATALOG:
        assert Path("docs/models", f"{model.id}.md").is_file(), model.id


def test_decision2_has_edge_and_quality_quantizations():
    model = catalog.get("decision-2.0-sol-2b")
    assert {variant.name for variant in model.variants} == {"q4f16", "q8"}
    assert model.default_variant.name == "q4f16"
    assert any(name.endswith(".onnx_data") for name in model.default_variant.extra_files)
    assert catalog.select_variant(model, "q8").role == "quality"


def test_decisiontune_is_fp32_only_and_has_no_score():
    model = catalog.get("decisiontune-1.0")
    assert [variant.name for variant in model.variants] == ["fp32"]
    assert model.capabilities.question_types == ("choice", "noul")
    assert model.capabilities.max_context_tokens == 8192


def test_frida_int8_declares_the_decisions_config():
    model = catalog.get("frida-decisions")
    variant = model.default_variant
    assert variant.name == "int8"
    assert set(variant.files) == {"model", "tokenizer", "decisions_config"}
    assert model.capabilities.languages == ("ru", "en")


def test_gliner_mobile_is_an_edge_variant_of_the_existing_model():
    model = catalog.get("gliner2.5-decide")
    mobile = catalog.select_variant(model, "q4f16-mobile")
    assert mobile.role == "edge"
    assert mobile.size_mb < model.default_variant.size_mb


def test_decision2_eos_defaults_to_q8():
    model = catalog.get("decision-2.0-eos-0.8b")
    assert {variant.name for variant in model.variants} == {"q8", "q4f16"}
    assert model.default_variant.name == "q8"
    assert catalog.select_variant(model, "q4f16").role == "edge"


def test_laya_typed_has_fp16_and_fp32_variants():
    model = catalog.get("laya-typed-decisions")
    assert {variant.name for variant in model.variants} == {"fp16", "fp32"}
    assert model.default_variant.name == "fp16"
    assert catalog.select_variant(model, "fp32").role == "quality"
