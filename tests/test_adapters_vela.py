"""Vela 3.1 adapter: sequence markers, split/fused readout and file roles."""

from __future__ import annotations

import pytest

from decision_toolkit.adapters import validate_adapter_files
from decision_toolkit.adapters.vela import VelaAdapter
from decision_toolkit.errors import AdapterNotAvailableError, InvalidQuestionError

CHOICE_Q = {
    "type": "choice",
    "instructions": "Which team?",
    "criteria": {"billing": "refunds", "tech": None},
}
NOUL_Q = {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "today", "false": "later"}}
SCORE_Q = {"type": "score", "instructions": "Tone?", "criteria": ["calm", "annoyed"]}

CONFIG = {
    "bos_token_id": 0,
    "eos_token_id": 0,
    "decision": {
        "marker_ids": {
            "[Q]": 100,
            "[O]": 101,
            "[SEP_SCHEMA]": 102,
            "[SEG_user]": 103,
        },
        "max_len": 128,
    },
}


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        # One token per call; the value depends on the text length only.
        return [10 + len(text)]


class FakeSession:
    def __init__(self, output):
        self.output = output
        self.feeds = None

    def run(self, output_names, feeds):
        numpy = pytest.importorskip("numpy")
        self.feeds = feeds
        return [numpy.asarray(self.output, dtype=numpy.float32)]


class FakeEngine:
    def __init__(self, files, logits):
        self.tokenizer = FakeTokenizer()
        self.files = files
        self.sessions = {
            "model": FakeSession([logits]),
            "encoder": FakeSession([[[0.0, 0.0, 0.0]]]),
            "head": FakeSession([logits]),
        }

    def read_json(self, role):
        assert role == "config"
        return CONFIG

    def session(self, role):
        return self.sessions[role]


def test_sequence_positions_and_pool():
    adapter = VelaAdapter()
    ids, positions, pool_start, pool_end, kind, labels, options = adapter._sequence(
        FakeTokenizer(), "state", CHOICE_Q, CONFIG
    )
    assert kind == "choice"
    assert labels == ["billing", "tech"]
    assert options == [("billing", "refunds"), ("tech", None)]
    assert ids[0] == 0 and ids[1] == 100
    assert ids[2] == 10 + len("Which team?")
    assert positions == [3, 5]
    assert ids[3] == 101 and ids[5] == 101
    assert ids[7] == 102
    assert ids[8] == 103
    assert pool_start == 8
    assert pool_end == 10
    assert ids[10] == 0


def test_split_layout_choice_and_noul():
    pytest.importorskip("numpy")
    engine = FakeEngine({"encoder": "e", "head": "h", "tokenizer": "t", "config": "c"}, [2.0, 0.0])
    answers = VelaAdapter().system_one(engine, "state", {"team": CHOICE_Q})
    assert answers["team"]["choice"] == "billing"
    assert answers["team"]["probabilities"]["billing"] == pytest.approx(0.880797, abs=1e-5)
    assert engine.sessions["head"].feeds["opt_mask"].shape == (1, 2)

    noul_engine = FakeEngine({"encoder": "e", "head": "h", "tokenizer": "t", "config": "c"}, [0.0, 2.0])
    noul = VelaAdapter().system_one(noul_engine, "state", {"urgent": NOUL_Q})
    assert noul["urgent"]["noul"] == pytest.approx(0.880797, abs=1e-5)


def test_fused_layout_uses_model_session():
    pytest.importorskip("numpy")
    engine = FakeEngine({"model": "m", "tokenizer": "t", "config": "c"}, [2.0, 0.0])
    answers = VelaAdapter().system_one(engine, "state", {"team": CHOICE_Q})
    assert answers["team"]["choice"] == "billing"


def test_score_is_rejected():
    with pytest.raises(InvalidQuestionError):
        VelaAdapter().system_one(
            FakeEngine({"model": "m", "tokenizer": "t", "config": "c"}, [0.0, 1.0]),
            "state",
            {"tone": SCORE_Q},
        )


def test_validate_files_accepts_fused_and_split():
    validate_adapter_files("vela3", {"model": "m", "tokenizer": "t", "config": "c"})
    validate_adapter_files(
        "vela3", {"encoder": "e", "head": "h", "tokenizer": "t", "config": "c"}
    )
    with pytest.raises(AdapterNotAvailableError):
        validate_adapter_files("vela3", {"encoder": "e", "tokenizer": "t", "config": "c"})
