"""FRIDA-Decisions adapter: packed T5 rows, margins and answer aggregation."""

from __future__ import annotations

import pytest

from decision_toolkit.adapters import frida as frida_module
from decision_toolkit.adapters._frida_packing import (
    FridaConfig,
    TokenizedRequest,
    build_rows,
    mean_readout,
    pack_rows,
)
from decision_toolkit.adapters.frida import FridaAdapter
from decision_toolkit.errors import InvalidQuestionError

CHOICE_Q = {
    "type": "choice",
    "instructions": "Which team?",
    "criteria": {"billing": "refunds", "tech": None},
}
NOUL_Q = {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "today", "false": "later"}}
SCORE_Q = {"type": "score", "instructions": "Tone?", "criteria": ["calm", "annoyed", "furious"]}

CONFIG = {
    "state_max_tokens": 512,
    "instruction_max_tokens": 96,
    "option_max_tokens": 256,
    "max_options_per_row": 16,
    "max_row_tokens": 1024,
    "align": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "instruction_suffixes": {
        "choice": "suffix",
        "score": "suffix",
        "noul": "suffix",
    },
    "yes_no_default_criteria": {"true": "Yes", "false": "No"},
}


class FakeTextEncoder:
    def __init__(self, *_args, **_kwargs):
        self.calls: list[str] = []

    def encode(self, text, cap=None):
        self.calls.append(text)
        ids = [10 + (ord(char) % 20) for char in text] or [10]
        return ids if cap is None else ids[:cap]

    def count(self, text):
        return len(self.encode(text))


class FakeSession:
    def __init__(self):
        self.feeds = None

    def run(self, output_names, feeds):
        numpy = pytest.importorskip("numpy")
        self.feeds = feeds
        rows, width = feeds["input_ids"].shape
        return [numpy.zeros((rows, width), dtype=numpy.float32)]


class FakeEngine:
    def __init__(self):
        self.model = FakeSession()
        self._config = dict(CONFIG)

    def path(self, role):
        assert role == "tokenizer"
        return "tokenizer.json"

    def read_json(self, role):
        assert role == "decisions_config"
        return self._config

    def session(self, role):
        assert role == "model"
        return self.model


def test_packing_block_mask_and_readout():
    pytest.importorskip("numpy")
    request = TokenizedRequest(
        state=[1, 2],
        questions=[[3]],
        options=[(0, [4, 5]), (0, [6, 7])],
    )
    rows, per_request = build_rows([request], FridaConfig(align=1))
    assert per_request == [2]
    batch = pack_rows(rows, FridaConfig(align=1))
    assert batch.input_ids.tolist() == [[1, 2, 3, 4, 5, 6, 7]]
    allowed = batch.allowed[0]
    assert allowed[0, 0] and allowed[1, 1]
    assert allowed[2, 0] and allowed[2, 2]
    assert allowed[3, 0] and allowed[3, 2] and allowed[3, 3]
    assert allowed[3, 4]
    assert not allowed[3, 5]
    assert not allowed[5, 3]
    assert allowed[4, 0] and allowed[4, 2] and allowed[4, 4]
    scores = pytest.importorskip("numpy").arange(7, dtype=pytest.importorskip("numpy").float32)
    assert mean_readout(scores.reshape(1, -1), batch.readout).tolist() == [3.5, 5.5]


def test_choice_uses_margins_and_option_texts(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(frida_module, "TextEncoder", FakeTextEncoder)
    engine = FakeEngine()
    answers = FridaAdapter().system_one(engine, "the state", {"team": CHOICE_Q})

    team = answers["team"]
    assert team["choice"] == "billing"  # equal margins: first option
    assert team["probabilities"]["billing"] == pytest.approx(0.5)
    assert team["probabilities"]["tech"] == pytest.approx(0.5)
    assert engine.model.feeds["allowed"].shape[0] == 1
    assert "input_ids" in engine.model.feeds and "buckets" in engine.model.feeds


def test_noul_uses_sigmoid_of_margin(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(frida_module, "TextEncoder", FakeTextEncoder)
    answers = FridaAdapter().system_one(FakeEngine(), "state", {"urgent": NOUL_Q})
    assert answers["urgent"]["noul"] == pytest.approx(0.5)


def test_score_expected_level(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(frida_module, "TextEncoder", FakeTextEncoder)
    answers = FridaAdapter().system_one(FakeEngine(), "state", {"tone": SCORE_Q})
    assert answers["tone"]["score"] == pytest.approx(1.0)
    assert answers["tone"]["legend"]["2"] == "furious"


def test_ranking_is_not_supported(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(frida_module, "TextEncoder", FakeTextEncoder)
    with pytest.raises(InvalidQuestionError):
        FridaAdapter().system_one(
            FakeEngine(),
            "state",
            {"best": {"type": "ranking", "instructions": "Best?", "criteria": {"a": "A", "b": "B"}}},
        )
