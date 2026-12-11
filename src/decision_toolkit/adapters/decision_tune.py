"""`decision_toolkit.adapters.decision_tune` — DecisionTune 1.0 layout.

Reference: ``decision-tune/decisiontune-1.0``.  One sequence per question:

    [CLS] question [SEP] [MASK] option_1 [MASK] option_2 ... [SEP] state [SEP]

A linear head scores the hidden state at every ``[MASK]`` marker; the
probabilities are the softmax of those scores.  A yes/no question uses the
options ``yes`` and ``no``.  The model has no score primitive.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from ..engine import OnnxEngine, encode
from ..errors import AdapterError, InvalidQuestionError
from ..schema import State
from .base import build_choice_answer, build_noul_answer, softmax

logger = logging.getLogger(__name__)

_SPECIAL = ("[MASK]", "[CLS]", "[SEP]", "[PAD]", "[UNK]")


def _clean(text: str) -> str:
    for token in _SPECIAL:
        text = text.replace(token, " ")
    return text


def _compact(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else _compact(value)


def _state_text(value: Any) -> str:
    if isinstance(value, State):
        return value.text
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " | ".join(
            f"{key}: {item if isinstance(item, str) else _compact(item)}"
            for key, item in value.items()
        )
    return _compact(value)


def _option_text(key: str, description: Any) -> str:
    if isinstance(description, str) and description.strip():
        return description
    if description is not None and description != "":
        return _as_text(description)
    return str(key).replace("_", " ")


def _token_id(tokenizer: Any, token: str) -> int:
    converter = getattr(tokenizer, "token_to_id", None)
    if callable(converter):
        value = converter(token)
        if isinstance(value, int) and value >= 0:
            return int(value)
    converter = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(converter):
        value = converter(token)
        if isinstance(value, int) and value >= 0:
            return int(value)
    ids = encode(tokenizer, token)
    if len(ids) == 1:
        return int(ids[0])
    raise AdapterError(f"the tokenizer does not expose the single token {token!r}")


class DecisionTuneAdapter:
    """System One over a DecisionTune 1.0 ONNX export."""

    name = "decision-tune"
    required_roles = frozenset({"model", "tokenizer", "config"})

    def __init__(self, *, max_length: int | None = None) -> None:
        self._max_length = max_length

    def _encode(self, tokenizer: Any, text: str) -> list[int]:
        return encode(tokenizer, _clean(text))

    def _sequence(
        self,
        tokenizer: Any,
        state: Any,
        instructions: Any,
        option_texts: list[str],
    ) -> tuple[list[int], list[int]]:
        cls_id = _token_id(tokenizer, "[CLS]")
        sep_id = _token_id(tokenizer, "[SEP]")
        mask_id = _token_id(tokenizer, "[MASK]")

        ids = [cls_id, *self._encode(tokenizer, _as_text(instructions)), sep_id]
        positions: list[int] = []
        for option in option_texts:
            positions.append(len(ids))
            ids.append(mask_id)
            ids.extend(self._encode(tokenizer, option))
        ids.extend([sep_id, *self._encode(tokenizer, _state_text(state)), sep_id])
        return ids, positions

    def _logits(
        self,
        engine: OnnxEngine,
        state: Any,
        instructions: Any,
        option_texts: list[str],
        max_length: int,
    ) -> list[float]:
        import numpy as np

        tokenizer = engine.tokenizer
        ids, positions = self._sequence(tokenizer, state, instructions, option_texts)
        if not positions:
            raise AdapterError("DecisionTune needs at least one option")
        if len(ids) > max_length:
            raise AdapterError(
                f"the DecisionTune sequence has {len(ids)} tokens, over the "
                f"{max_length}-token limit; it is never truncated"
            )
        input_ids = np.asarray([ids], dtype=np.int64)
        outputs = engine.session("model").run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": np.ones_like(input_ids),
                "positions": np.asarray(positions, dtype=np.int64),
            },
        )
        logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1).tolist()
        if len(logits) < len(option_texts):
            raise AdapterError(
                f"the DecisionTune graph returned {len(logits)} logits for "
                f"{len(option_texts)} options"
            )
        return logits[: len(option_texts)]

    def system_one(
        self,
        engine: OnnxEngine,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
    ) -> Mapping[str, Mapping[str, Any]]:
        try:
            config = engine.read_json("config")
        except Exception:  # noqa: BLE001 - a custom model may not declare a config
            config = {}
        max_length = self._max_length or int(
            config.get("max_position_embeddings", 8_192) if isinstance(config, Mapping) else 8_192
        )

        answers: dict[str, dict[str, Any]] = {}
        for name, question in questions.items():
            kind = str(question.get("type"))
            if kind == "score":
                raise InvalidQuestionError("DecisionTune does not support score questions")
            if kind not in {"choice", "noul"}:
                raise InvalidQuestionError(f"DecisionTune does not support question type {kind!r}")

            if kind == "choice":
                criteria = question.get("criteria")
                if not isinstance(criteria, Mapping) or len(criteria) < 2:
                    raise InvalidQuestionError(
                        "a DecisionTune choice needs an object with at least two options"
                    )
                labels = [str(label) for label in criteria]
                option_texts = [
                    _option_text(label, description)
                    for label, description in criteria.items()
                ]
            else:
                labels = ["yes", "no"]
                option_texts = ["yes", "no"]

            logits = self._logits(
                engine,
                state,
                question.get("instructions") or "",
                option_texts,
                max_length,
            )
            probabilities = softmax(logits)
            if kind == "choice":
                answers[name] = build_choice_answer(labels, probabilities)
            else:
                answers[name] = build_noul_answer(probabilities[0], probabilities[1])
        return answers


__all__ = ["DecisionTuneAdapter"]
