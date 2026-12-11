"""`decision_toolkit.adapters.frida` — FRIDA-Decisions packed T5 layout.

Reference: ``ai-forever/FRIDA-Decisions`` (MIT).  The int8 ONNX graph takes the
packed layout (``input_ids``, ``buckets``, ``allowed``) and returns one head
score per token; a candidate's margin is the mean over its own tokens.

This adapter exposes the ``choice``, ``noul`` and ``score`` primitives.  FRIDA's
``ranking`` primitive is not part of the core vocabulary and is not projected.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from typing import Any

from ..engine import OnnxEngine
from ..errors import AdapterError, InvalidQuestionError
from ..schema import State
from ._frida_packing import (
    Candidate,
    FridaConfig,
    TextEncoder,
    build_rows,
    mean_readout,
    pack_rows,
    tokenize,
)
from .base import build_choice_answer, build_noul_answer, build_score_answer, softmax

logger = logging.getLogger(__name__)


def _render_content(value: Any) -> str:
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


class FridaAdapter:
    """System One over a FRIDA-Decisions int8 ONNX export."""

    name = "frida"
    required_roles = frozenset({"model", "tokenizer", "decisions_config"})

    def __init__(self, *, state_max: int | None = None, rows_per_forward: int | None = 4) -> None:
        self._state_max = state_max
        self._rows_per_forward = rows_per_forward

    @staticmethod
    def _options(
        question: Mapping[str, Any], config: FridaConfig
    ) -> tuple[str, list[str], list[str], list[str]]:
        kind = str(question.get("type"))
        if kind == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, Mapping) or len(criteria) < 2:
                raise InvalidQuestionError(
                    "a FRIDA choice needs an object with at least two options"
                )
            labels = [str(label) for label in criteria]
            texts = [
                label if description is None else f"{label}: {_render_content(description)}"
                for label, description in criteria.items()
            ]
            return kind, labels, texts, labels
        if kind == "score":
            levels = question.get("criteria")
            if (
                not isinstance(levels, list)
                or isinstance(levels, (str, bytes))
                or len(levels) < 2
            ):
                raise InvalidQuestionError(
                    "a FRIDA score needs an ordered list of at least two levels"
                )
            texts = [_render_content(level) for level in levels]
            return (
                kind,
                [str(index) for index in range(len(levels))],
                texts,
                texts,
            )
        if kind == "noul":
            criteria = question.get("criteria") or {}
            if not isinstance(criteria, Mapping):
                criteria = {}
            defaults = config.yes_no_default_criteria
            labels = ["true", "false"]
            texts = [
                _render_content(criteria.get(label, defaults[label])) for label in labels
            ]
            return kind, labels, texts, labels
        raise InvalidQuestionError(f"FRIDA does not support question type {kind!r}")

    def _candidates(
        self, state: Any, questions: Mapping[str, Mapping[str, Any]], config: FridaConfig
    ) -> tuple[list[Candidate], dict[str, tuple[str, list[str], list[str]]]]:
        state_text = _render_content(state)
        candidates: list[Candidate] = []
        metadata: dict[str, tuple[str, list[str], list[str]]] = {}
        for name, question in questions.items():
            kind, labels, texts, display = self._options(question, config)
            instructions = _render_content(question.get("instructions") or "")
            suffix = config.instruction_suffixes.get(kind)
            if suffix is None:
                raise InvalidQuestionError(f"FRIDA has no instruction suffix for {kind!r}")
            instruction = instructions + "\n\n" + suffix
            metadata[name] = (kind, labels, display)
            for label, text in zip(labels, texts):
                candidates.append(
                    Candidate(
                        question_id=name,
                        option_id=label,
                        instruction=instruction,
                        state=state_text,
                        text=text,
                    )
                )
        if not candidates:
            raise InvalidQuestionError("FRIDA needs at least one question")
        return candidates, metadata

    def _score(
        self,
        engine: OnnxEngine,
        candidates: list[Candidate],
        config: FridaConfig,
        state_max: int,
    ) -> list[float]:
        import numpy as np

        encoder = TextEncoder(engine.path("tokenizer"))
        tokenized = tokenize(candidates, encoder, config, state_max)
        rows, _ = build_rows([tokenized], config)
        if not rows:
            raise AdapterError("FRIDA produced no packed rows")

        margins: list[float] = []
        step = self._rows_per_forward or len(rows)
        session = engine.session("model")
        for start in range(0, len(rows), step):
            batch = pack_rows(rows[start : start + step], config)
            scores = session.run(
                ["token_scores"],
                {
                    "input_ids": batch.input_ids,
                    "buckets": batch.buckets,
                    "allowed": batch.allowed,
                },
            )[0]
            margins += mean_readout(np.asarray(scores), batch.readout).tolist()
        return margins

    def system_one(
        self,
        engine: OnnxEngine,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
    ) -> Mapping[str, Mapping[str, Any]]:
        try:
            raw_config = engine.read_json("decisions_config")
        except Exception:  # noqa: BLE001 - a custom model may not declare a config
            raw_config = {}
        config = FridaConfig.from_mapping(raw_config)
        state_max = self._state_max or config.state_max_tokens
        candidates, metadata = self._candidates(state, questions, config)
        margins = self._score(engine, candidates, config, state_max)

        # Detect the official packing's right-truncation so strict mode can see it.
        encoder = TextEncoder(engine.path("tokenizer"))
        state_text = candidates[0].state
        truncated_state = encoder.count(state_text) > state_max
        truncated_instruction = any(
            encoder.count(candidate.instruction) > config.instruction_max_tokens
            for candidate in candidates
        )
        truncated_option = any(
            encoder.count(candidate.text) > config.option_max_tokens - 1
            for candidate in candidates
        )
        warnings: list[str] = []
        if truncated_state:
            warnings.append(f"state was truncated to fit state_max={state_max}")
        if truncated_instruction:
            warnings.append(
                f"question instructions were truncated to fit "
                f"instruction_max_tokens={config.instruction_max_tokens}"
            )
        if truncated_option:
            warnings.append(
                f"an option was truncated to fit "
                f"option_max_tokens={config.option_max_tokens}"
            )

        grouped: dict[str, list[float]] = {name: [] for name in questions}
        for cursor, candidate in enumerate(candidates):
            grouped[candidate.question_id].append(float(margins[cursor]))

        answers: dict[str, dict[str, Any]] = {}
        for name, (kind, labels, display) in metadata.items():
            values = grouped[name]
            if kind == "noul":
                by_label = dict(zip(labels, values))
                p_true = 1.0 / (1.0 + math.exp(-(by_label["true"] - by_label["false"])))
                answer = build_noul_answer(p_true, 1.0 - p_true)
            elif kind == "choice":
                answer = build_choice_answer(labels, softmax(values))
            else:
                answer = build_score_answer(display, softmax(values))
            if warnings:
                answer["truncated"] = True
                answer["warnings"] = list(warnings)
            answers[name] = answer
        return answers


__all__ = ["FridaAdapter"]
