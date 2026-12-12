"""`decision_toolkit.adapters.vela` — Vela 3.1 pico decision head.

The Vela pico package ships an encoder-only int8 ONNX.  This adapter targets the
fused decision graph exported by the toolkit:

    [BOS] [Q] instructions [O] opt0 [O] opt1 … [SEP_SCHEMA] [SEG_user] state [EOS]

The graph takes the token ids, the positions of the [Q] and [O] marker tokens
and the pool range of the state, and returns one logit per option from Vela's
cosine/tau + MLP readout.  `noul` is a two-option choice ``{no, yes}``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from ..engine import OnnxEngine, encode
from ..errors import AdapterError, InvalidQuestionError
from ..schema import State
from .base import (
    build_choice_answer,
    build_noul_answer,
    question_options,
    softmax,
)

logger = logging.getLogger(__name__)


class VelaAdapter:
    """System One over the Vela 3.1 pico fused decision graph."""

    name = "vela3"
    # Fused `model`, or the split int8 `encoder` + `head` layout.
    required_roles = frozenset({"tokenizer", "config"})

    @staticmethod
    def _text(value: Any) -> str:
        if isinstance(value, State):
            return value.text
        if isinstance(value, str):
            return value
        if value is None:
            return ""
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _option_text(name: str, description: str | None) -> str:
        return str(name) if not description else f"{name}: {description}"

    def _sequence(
        self,
        tokenizer: Any,
        state_text: str,
        question: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> tuple[list[int], list[int], int, int, str, list[str], list[tuple[str, str | None]]]:
        decision = config.get("decision")
        if not isinstance(decision, Mapping):
            raise AdapterError("the Vela config has no 'decision' section")
        markers = decision.get("marker_ids")
        if not isinstance(markers, Mapping):
            raise AdapterError("the Vela config has no decision.marker_ids")
        max_len = int(decision.get("max_len", 32768))

        kind, labels, descriptions = question_options(question)
        if kind == "score":
            raise InvalidQuestionError(
                "Vela 3.1 pico exposes choice and noul decisions; score is not supported"
            )
        if kind == "noul":
            options = [("no", descriptions[1]), ("yes", descriptions[0])]
        else:
            options = list(zip(labels, descriptions))

        marker = {key: int(value) for key, value in markers.items()}
        ids = [int(config["bos_token_id"]), marker["[Q]"]]
        ids.extend(encode(tokenizer, str(question.get("instructions") or "")))
        positions: list[int] = []
        for name, description in options:
            positions.append(len(ids))
            ids.append(marker["[O]"])
            ids.extend(encode(tokenizer, self._option_text(name, description)))
        ids.append(marker["[SEP_SCHEMA]"])
        pool_start = len(ids)
        ids.append(marker["[SEG_user]"])
        ids.extend(encode(tokenizer, state_text))
        pool_end = len(ids)
        ids.append(int(config["eos_token_id"]))
        if len(ids) > max_len:
            raise AdapterError(
                f"input is {len(ids)} tokens, over the model's {max_len}-token limit"
            )
        return ids, positions, pool_start, pool_end, kind, labels, options

    def system_one(
        self, engine: OnnxEngine, state: Any, questions: Mapping[str, Mapping[str, Any]]
    ) -> Mapping[str, Mapping[str, Any]]:
        import numpy as np

        config = engine.read_json("config")
        state_text = self._text(state)
        answers: dict[str, dict[str, Any]] = {}
        for name, question in questions.items():
            ids, positions, pool_start, pool_end, kind, labels, options = self._sequence(
                engine.tokenizer, state_text, question, config
            )
            input_ids = np.asarray([ids], dtype=np.int64)
            feeds = {
                "input_ids": input_ids,
                "attention_mask": np.ones_like(input_ids),
                "q_pos": np.asarray([1], dtype=np.int64),
                "opt_pos": np.asarray([positions], dtype=np.int64),
                "opt_mask": np.ones((1, len(positions)), dtype=bool),
                "pool_start": np.asarray([pool_start], dtype=np.int64),
                "pool_end": np.asarray([pool_end], dtype=np.int64),
            }
            if "model" in engine.files:
                logits = engine.session("model").run(None, feeds)[0][0]
            elif "encoder" in engine.files and "head" in engine.files:
                hidden = engine.session("encoder").run(
                    None,
                    {
                        "input_ids": input_ids,
                        "attention_mask": feeds["attention_mask"],
                    },
                )[0]
                logits = engine.session("head").run(
                    None,
                    {
                        "hidden": hidden,
                        "q_pos": feeds["q_pos"],
                        "opt_pos": feeds["opt_pos"],
                        "opt_mask": feeds["opt_mask"],
                        "pool_start": feeds["pool_start"],
                        "pool_end": feeds["pool_end"],
                    },
                )[0][0]
            else:
                raise AdapterError(
                    "the Vela variant declares neither a fused 'model' nor an "
                    "'encoder' + 'head' pair"
                )
            probabilities = softmax([float(value) for value in logits[: len(options)]])
            if kind == "noul":
                # Vela orders the two options [no, yes]
                answers[name] = build_noul_answer(probabilities[1], probabilities[0])
            else:
                answers[name] = build_choice_answer(labels, probabilities)
        return answers


__all__ = ["VelaAdapter"]
