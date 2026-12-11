"""DecisionTune 1.0 adapter: [MASK] markers, linear readout and limits."""

from __future__ import annotations

import pytest

from decision_toolkit.adapters.decision_tune import DecisionTuneAdapter
from decision_toolkit.errors import AdapterError, InvalidQuestionError

CHOICE_Q = {
    "type": "choice",
    "instructions": "Which team?",
    "criteria": {"billing": "refunds", "shipping": "delivery", "tech": None},
}
NOUL_Q = {"type": "noul", "instructions": "Refund?", "criteria": None}
SCORE_Q = {"type": "score", "instructions": "Tone?", "criteria": ["calm", "annoyed"]}


class FakeTokenizer:
    def __init__(self):
        self.calls: list[str] = []
        self._special = {"[CLS]": 1, "[SEP]": 2, "[MASK]": 3}
        self._vocab: dict[str, int] = dict(self._special)

    def token_to_id(self, token):
        return self._special.get(token)

    def encode(self, text, add_special_tokens=False):
        self.calls.append(text)
        if text not in self._vocab:
            self._vocab[text] = len(self._vocab) + 10
        return [self._vocab[text]]


class FakeSession:
    def __init__(self, logits):
        self.logits = list(logits)
        self.feeds = None

    def run(self, output_names, feeds):
        numpy = pytest.importorskip("numpy")
        self.feeds = feeds
        return [numpy.asarray(self.logits, dtype=numpy.float32)]


class FakeEngine:
    def __init__(self, logits, config=None):
        self.tokenizer = FakeTokenizer()
        self.model = FakeSession(logits)
        self._config = config or {"max_position_embeddings": 8_192}

    def read_json(self, role):
        assert role == "config"
        return self._config

    def session(self, role):
        assert role == "model"
        return self.model


def test_choice_uses_mask_positions_and_description_text():
    pytest.importorskip("numpy")
    engine = FakeEngine([0.0, 2.0, 0.0])
    answers = DecisionTuneAdapter().system_one(engine, "Order arrived broken.", {"team": CHOICE_Q})

    team = answers["team"]
    assert team["choice"] == "shipping"
    assert team["probabilities"]["shipping"] == pytest.approx(0.786986, abs=1e-5)
    calls = engine.tokenizer.calls
    assert calls[0] == "Which team?"
    assert calls[1] == "refunds"
    assert calls[2] == "delivery"
    assert calls[3] == "tech"
    assert len(engine.model.feeds["positions"]) == 3
    assert engine.model.feeds["positions"][0] == 3  # after [CLS] + question + [SEP]


def test_noul_returns_probability_yes():
    pytest.importorskip("numpy")
    answers = DecisionTuneAdapter().system_one(FakeEngine([2.0, 0.0]), "state", {"refund": NOUL_Q})
    assert answers["refund"]["noul"] == pytest.approx(0.880797, abs=1e-5)
    assert answers["refund"]["probabilities"]["false"] == pytest.approx(0.119203, abs=1e-5)


def test_score_is_not_supported():
    pytest.importorskip("numpy")
    with pytest.raises(InvalidQuestionError):
        DecisionTuneAdapter().system_one(FakeEngine([0.0, 1.0]), "state", {"tone": SCORE_Q})


def test_over_limit_is_an_error_not_truncation():
    pytest.importorskip("numpy")
    with pytest.raises(AdapterError) as excinfo:
        DecisionTuneAdapter().system_one(
            FakeEngine([0.0, 1.0], {"max_position_embeddings": 1}),
            "state",
            {"team": CHOICE_Q},
        )
    assert "never truncated" in str(excinfo.value)


def test_choice_needs_two_options():
    pytest.importorskip("numpy")
    with pytest.raises(InvalidQuestionError):
        DecisionTuneAdapter().system_one(
            FakeEngine([0.0]),
            "state",
            {"team": {"type": "choice", "instructions": "Which?", "criteria": {"only": None}}},
        )
