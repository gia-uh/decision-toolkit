"""`decision_toolkit.adapters.decision2` — Decision 2.0 typed-decision layout.

Reference: ``vllm-sr/Decision-2.0-*`` (vLLM Semantic Router).  One prompt per
question:

    Context:
    <state>

    Task type: <choice|noul|score>
    Question:
    <instructions>
    Options:
    <option>
    {"description": ..., "key": ...}
    </option>
    ...

    Select the single option best supported by the context and instructions.
    Decision:

The graph receives ``input_ids``, ``attention_mask``, ``answer_pos`` and
``option_pos``; it returns one CandidateHead score per option.  Scores are
softmaxed (temperature 1); an optional ``decision2.score_bias[L]`` is added to
the logits of an L-level score question before the softmax.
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
    build_score_answer,
    softmax,
)

logger = logging.getLogger(__name__)

_PROMPT_SUFFIX = (
    "\n\nSelect the single option best supported by the context and instructions.\nDecision:"
)


def _render(value: Any) -> str:
    """Strings pass through; any other JSON value becomes compact sorted JSON."""
    if isinstance(value, State):
        return value.text
    if isinstance(value, str):
        return value
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _canonical(value: Any) -> str:
    return _render(value)


class Decision2Adapter:
    """System One over a Decision 2.0 ONNX export."""

    name = "decision2"
    required_roles = frozenset({"model", "tokenizer", "config"})

    def __init__(self, *, max_input_tokens: int | None = None) -> None:
        self._max_input_tokens = max_input_tokens

    # ------------------------------------------------------------- questions
    @staticmethod
    def _options(question: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        kind = str(question.get("type"))
        if kind == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, Mapping) or len(criteria) < 2:
                raise InvalidQuestionError(
                    "a Decision 2.0 choice needs an object with at least two options"
                )
            options = [
                {
                    "key": str(label),
                    "description": None if description is None else _render(description),
                }
                for label, description in criteria.items()
            ]
        elif kind == "noul":
            criteria = question.get("criteria") or {}
            if not isinstance(criteria, Mapping):
                criteria = {}
            options = [
                {
                    "key": "false",
                    "description": _render(criteria.get("false", "No")),
                },
                {
                    "key": "true",
                    "description": _render(criteria.get("true", "Yes")),
                },
            ]
        elif kind == "score":
            levels = question.get("criteria")
            if (
                not isinstance(levels, list)
                or isinstance(levels, (str, bytes))
                or len(levels) < 2
            ):
                raise InvalidQuestionError(
                    "a Decision 2.0 score needs an ordered list of at least two levels"
                )
            options = [
                {"key": str(index), "description": _render(level)}
                for index, level in enumerate(levels)
            ]
        else:
            raise InvalidQuestionError(f"Decision 2.0 does not support question type {kind!r}")
        return kind, options

    # -------------------------------------------------------------- inference
    @staticmethod
    def _prompt(
        state: Any,
        kind: str,
        instructions: Any,
        options: list[dict[str, Any]],
    ) -> tuple[str, list[str], str]:
        prefix = (
            f"Context:\n{_render(state)}\n\n"
            f"Task type: {kind}\n"
            f"Question:\n{_render(instructions)}\n"
            "Options:"
        )
        rendered = [
            "\n<option>\n" + _canonical(option) + "\n</option>" for option in options
        ]
        return prefix, rendered, _PROMPT_SUFFIX

    def _scores(
        self,
        engine: OnnxEngine,
        state: Any,
        kind: str,
        instructions: Any,
        options: list[dict[str, Any]],
        max_input_tokens: int,
        score_bias: Mapping[str, Any],
    ) -> list[float]:
        import numpy as np

        tokenizer = engine.tokenizer
        prefix, option_texts, suffix = self._prompt(state, kind, instructions, options)

        ids = encode(tokenizer, prefix)
        endpoints: list[int] = []
        for option in option_texts:
            part = encode(tokenizer, option)
            if not part:
                raise AdapterError("a Decision 2.0 option tokenized to nothing")
            ids.extend(part)
            endpoints.append(len(ids) - 1)
        tail = encode(tokenizer, suffix)
        if not tail:
            raise AdapterError("the Decision 2.0 query tokenized to nothing")
        ids.extend(tail)
        if len(ids) > max_input_tokens:
            raise AdapterError(
                f"the Decision 2.0 prompt has {len(ids)} tokens, over the "
                f"{max_input_tokens}-token limit; it is never truncated"
            )

        input_ids = np.asarray([ids], dtype=np.int64)
        outputs = engine.session("model").run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": np.ones_like(input_ids),
                "answer_pos": np.asarray([len(ids) - 1], dtype=np.int64),
                "option_pos": np.asarray([endpoints], dtype=np.int64),
            },
        )
        logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1).tolist()
        if len(logits) < len(options):
            raise AdapterError(
                f"the Decision 2.0 graph returned {len(logits)} logits for "
                f"{len(options)} options"
            )
        logits = logits[: len(options)]

        if kind == "score":
            offsets = score_bias.get(str(len(options)))
            if offsets is None:
                offsets = score_bias.get(len(options))  # type: ignore[index]
            if offsets is not None:
                if len(offsets) != len(logits):
                    raise AdapterError(
                        f"score_bias for {len(options)} levels has {len(offsets)} values"
                    )
                logits = [float(value) + float(bias) for value, bias in zip(logits, offsets)]
        return logits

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
        section = config.get("decision2") if isinstance(config, Mapping) else None
        if not isinstance(section, Mapping):
            section = {}
        max_input_tokens = self._max_input_tokens or int(
            section.get("max_input_tokens", 16_384)
        )
        score_bias = section.get("score_bias") or {}
        if not isinstance(score_bias, Mapping):
            score_bias = {}

        answers: dict[str, dict[str, Any]] = {}
        for name, question in questions.items():
            kind, options = self._options(question)
            labels = [str(option["key"]) for option in options]
            logits = self._scores(
                engine,
                state,
                kind,
                question.get("instructions") or "",
                options,
                max_input_tokens,
                score_bias,
            )
            probabilities = softmax(logits)
            if kind == "choice":
                answers[name] = build_choice_answer(labels, probabilities)
            elif kind == "noul":
                by_label = dict(zip(labels, probabilities))
                answers[name] = build_noul_answer(
                    by_label["true"], by_label["false"]
                )
            else:
                # The graph's option keys are 0..L-1; the answer legend needs the
                # level descriptions, not those keys.
                levels = [str(option["description"]) for option in options]
                answers[name] = build_score_answer(levels, probabilities)
        return answers


__all__ = ["Decision2Adapter"]
