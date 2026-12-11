"""Decision 2.0 adapter: segmented prompt, option endpoints and score bias."""

from __future__ import annotations

import pytest

from decision_toolkit.adapters.decision2 import Decision2Adapter
from decision_toolkit.errors import AdapterError, InvalidQuestionError

CHOICE_Q = {
    "type": "choice",
    "instructions": "Which team?",
    "criteria": {"billing": "refunds", "tech": None},
}
NOUL_Q = {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "today", "false": "later"}}
SCORE_Q = {"type": "score", "instructions": "Tone?", "criteria": ["calm", "annoyed", "furious"]}


class FakeTokenizer:
    def __init__(self):
        self.calls: list[str] = []
        self._vocab: dict[str, int] = {}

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
        return [numpy.asarray([self.logits], dtype=numpy.float32)]


class FakeEngine:
    def __init__(self, logits, config=None):
        self.tokenizer = FakeTokenizer()
        self.model = FakeSession(logits)
        self._config = config or {
            "decision2": {"max_input_tokens": 16_384, "score_bias": {}}
        }

    def read_json(self, role):
        assert role == "config"
        return self._config

    def session(self, role):
        assert role == "model"
        return self.model


def test_choice_uses_segmented_prompt_and_option_positions():
    pytest.importorskip("numpy")
    engine = FakeEngine([2.0, 0.0])
    answers = Decision2Adapter().system_one(engine, "the state", {"team": CHOICE_Q})

    team = answers["team"]
    assert team["choice"] == "billing"
    assert team["probabilities"]["billing"] == pytest.approx(0.880797, abs=1e-5)
    calls = engine.tokenizer.calls
    assert calls[0].startswith("Context:\nthe state\n\nTask type: choice\nQuestion:\nWhich team?\nOptions:")
    assert calls[1] == '\n<option>\n{"description":"refunds","key":"billing"}\n</option>'
    assert calls[2] == '\n<option>\n{"description":null,"key":"tech"}\n</option>'
    assert calls[-1].endswith("Decision:")
    assert len(engine.model.feeds["option_pos"][0]) == 2
    assert engine.model.feeds["answer_pos"][0] == engine.model.feeds["input_ids"].shape[1] - 1


def test_noul_maps_true_and_false():
    pytest.importorskip("numpy")
    answers = Decision2Adapter().system_one(FakeEngine([0.0, 2.0]), "state", {"urgent": NOUL_Q})
    urgent = answers["urgent"]
    assert urgent["noul"] == pytest.approx(0.880797, abs=1e-5)
    assert urgent["probabilities"]["false"] == pytest.approx(0.119203, abs=1e-5)


def test_score_levels_and_legend():
    pytest.importorskip("numpy")
    answers = Decision2Adapter().system_one(FakeEngine([0.0, 0.0, 0.0]), "state", {"tone": SCORE_Q})
    assert answers["tone"]["score"] == pytest.approx(1.0)
    assert answers["tone"]["legend"]["2"] == "furious"


def test_score_bias_is_applied_before_softmax():
    pytest.importorskip("numpy")
    config = {
        "decision2": {"max_input_tokens": 16_384, "score_bias": {"3": [2.0, 0.0, 0.0]}}
    }
    answers = Decision2Adapter().system_one(
        FakeEngine([0.0, 0.0, 0.0], config), "state", {"tone": SCORE_Q}
    )
    assert answers["tone"]["probabilities"]["0"] == pytest.approx(0.786986, abs=1e-5)


def test_over_limit_is_an_error_not_truncation():
    pytest.importorskip("numpy")
    config = {"decision2": {"max_input_tokens": 1, "score_bias": {}}}
    with pytest.raises(AdapterError) as excinfo:
        Decision2Adapter().system_one(FakeEngine([0.0, 1.0], config), "state", {"team": CHOICE_Q})
    assert "never truncated" in str(excinfo.value)


def test_choice_needs_two_options():
    pytest.importorskip("numpy")
    with pytest.raises(InvalidQuestionError):
        Decision2Adapter().system_one(
            FakeEngine([0.0]),
            "state",
            {"team": {"type": "choice", "instructions": "Which?", "criteria": {"only": None}}},
        )
