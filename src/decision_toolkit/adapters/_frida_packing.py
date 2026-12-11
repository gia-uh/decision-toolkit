"""Packing helpers for the FRIDA-Decisions ONNX contract.

Ported from ``ai-forever/FRIDA-Decisions`` (MIT), file
``decisions/v1/frida_decisions/packing.py`` and the small configuration /
candidate types it needs.  The packing is pure numpy so the adapter can run the
int8 ONNX encoder without torch.

A request becomes rows shaped as::

    [state] [question] [option 1] [option 2] ...

with a block mask: the state sees only itself, a question sees the state and
itself, and an option sees the state, its question and itself.  Options never
see each other, so an option's score does not depend on the other options in
its row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- config
DEFAULT_INSTRUCTION_SUFFIXES = {
    "choice": (
        "Оцени, является ли вариант, описанный в кандидате, "
        "подходящим ответом на вопрос выше, с учётом сведений в запросе. "
        "Суди о варианте по его описанию, а не по одной лишь тематической близости."
    ),
    "score": (
        "Оцени, точно ли уровень, описанный в кандидате, "
        "характеризует запрос в рамках оценки выше. "
        "Суди об уровне по его описанию, а не по одной лишь тематической близости."
    ),
    "noul": (
        "Оцени, верно ли кандидат описывает ответ на вопрос выше, "
        "с учётом сведений в запросе. "
        "Отвечай утвердительно, если этот вариант выполняется, иначе отрицательно."
    ),
    "ranking": (
        "Оцени, насколько кандидат подходит под вопрос выше с учётом сведений "
        "в запросе. Кандидат — это сам материал, а не описание варианта: "
        "суди по его содержанию, а не по одной лишь тематической близости."
    ),
}

DEFAULT_YES_NO_CRITERIA = {
    "true": "The answer to the question is yes.",
    "false": "The answer to the question is no.",
}


@dataclass
class FridaConfig:
    state_max_tokens: int = 512
    instruction_max_tokens: int = 96
    option_max_tokens: int = 256
    max_options_per_row: int = 16
    max_row_tokens: int = 1024
    align: int = 8
    eos_token_id: int = 2
    pad_token_id: int = 0
    tokenizer_max_length: int = 1024
    num_buckets: int = 32
    max_distance: int = 128
    instruction_suffixes: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_INSTRUCTION_SUFFIXES)
    )
    yes_no_default_criteria: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_YES_NO_CRITERIA)
    )
    format_version: int = 1

    @classmethod
    def from_mapping(cls, data: Any) -> FridaConfig:
        if not isinstance(data, dict):
            return cls()
        known = {item.name for item in cls.__dataclass_fields__.values()}
        values = {key: value for key, value in data.items() if key in known}
        return cls(**values)


# --------------------------------------------------------------------------- candidates
@dataclass(frozen=True)
class Candidate:
    question_id: str
    option_id: str
    instruction: str
    state: str
    text: str


# --------------------------------------------------------------------------- tokens
class TextEncoder:
    """Tokenizer wrapper: raw token ids, no special tokens, no truncation."""

    def __init__(self, tokenizer_file: str | Path):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def encode(self, text: str, cap: int | None = None) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return ids if cap is None else ids[:cap]

    def count(self, text: str) -> int:
        return len(self.encode(text))


@dataclass
class TokenizedRequest:
    state: list[int]
    questions: list[list[int]]
    options: list[tuple[int, list[int]]]


def tokenize(
    candidates: list[Candidate],
    encoder: TextEncoder,
    config: FridaConfig,
    state_max: int | None = None,
) -> TokenizedRequest:
    state_max = config.state_max_tokens if state_max is None else state_max
    state = encoder.encode(candidates[0].state, state_max)
    questions: list[list[int]] = []
    options: list[tuple[int, list[int]]] = []
    index: dict[str, int] = {}
    for candidate in candidates:
        if candidate.question_id not in index:
            index[candidate.question_id] = len(questions)
            questions.append(
                encoder.encode(candidate.instruction, config.instruction_max_tokens)
            )
        body = (
            encoder.encode(candidate.text, config.option_max_tokens - 1)
            + [config.eos_token_id]
        )
        options.append((index[candidate.question_id], body))
    return TokenizedRequest(state, questions, options)


# --------------------------------------------------------------------------- rows
@dataclass
class Row:
    ids: list[int] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)
    questions: list[tuple[int, int]] = field(default_factory=list)
    options: list[tuple[int, int, int, int]] = field(default_factory=list)


def layout_rows(
    request: TokenizedRequest,
    budget_offset: int,
    max_options: int,
    max_tokens: int,
) -> list[Row]:
    prefix_len = len(request.state)
    rows: list[Row] = []
    row = Row()
    current_q: int | None = None
    q_span: tuple[int, int] | None = None
    q_offset = 0
    for question_index, body in request.options:
        if question_index != current_q:
            current_q, q_span = question_index, None
        question_body = request.questions[question_index]
        pending = 0 if q_span is not None else len(question_body)
        option_count = len(row.options)
        if option_count >= max_options or (
            option_count
            and budget_offset + len(row.ids) + pending + len(body) > max_tokens
        ):
            rows.append(row)
            row, q_span = Row(), None
        if q_span is None:
            start = len(row.ids)
            row.ids += question_body
            row.positions += range(prefix_len, prefix_len + len(question_body))
            q_span = (start, len(row.ids))
            q_offset = prefix_len + len(question_body)
            row.questions.append(q_span)
        start = len(row.ids)
        row.ids += body
        row.positions += range(q_offset, q_offset + len(body))
        row.options.append((start, len(row.ids), *q_span))
    if row.options:
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- buckets
@lru_cache(maxsize=8)
def _distance_buckets(num_buckets: int, max_distance: int) -> np.ndarray:
    half = num_buckets // 2
    exact = half // 2
    n = np.arange(max_distance + 1, dtype=np.int64)
    ratio = np.log(np.maximum(n, 1).astype(np.float32) / np.float32(exact))
    scaled = ratio / np.log(np.float32(max_distance / exact)) * np.float32(half - exact)
    large = exact + scaled.astype(np.int64)
    return np.where(n < exact, n, np.minimum(large, half - 1)).astype(np.uint8)


def relative_buckets(
    q_pos: np.ndarray, k_pos: np.ndarray, num_buckets: int, max_distance: int
) -> np.ndarray:
    rel = k_pos[None, :].astype(np.int64) - q_pos[:, None].astype(np.int64)
    lut = _distance_buckets(num_buckets, max_distance)
    out = lut[np.minimum(np.abs(rel), max_distance)]
    return out + (rel > 0).astype(np.uint8) * np.uint8(num_buckets // 2)


# --------------------------------------------------------------------------- readout
@dataclass
class Readout:
    row: np.ndarray
    col: np.ndarray
    slot: np.ndarray
    count: int


def _readout(spans: list[tuple[int, int, int]]) -> Readout:
    rows: list[int] = []
    cols: list[int] = []
    slots: list[int] = []
    for slot, (row, start, end) in enumerate(spans):
        rows += [row] * (end - start)
        cols += range(start, end)
        slots += [slot] * (end - start)
    return Readout(
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(slots, dtype=np.int64),
        len(spans),
    )


def mean_readout(values: np.ndarray, readout: Readout) -> np.ndarray:
    picked = values[readout.row, readout.col].astype(np.float64)
    sums = np.zeros((readout.count,) + picked.shape[1:], dtype=np.float64)
    np.add.at(sums, readout.slot, picked)
    counts = np.bincount(readout.slot, minlength=readout.count).astype(np.float64)
    return sums / counts.reshape((-1,) + (1,) * (picked.ndim - 1))


@dataclass
class PackedBatch:
    input_ids: np.ndarray
    buckets: np.ndarray
    allowed: np.ndarray
    readout: Readout
    lengths: list[int]


def build_rows(
    requests: list[TokenizedRequest], config: FridaConfig
) -> tuple[list[tuple[list[int], Row]], list[int]]:
    rows: list[tuple[list[int], Row]] = []
    per_request: list[int] = []
    for request in requests:
        layout = layout_rows(
            request,
            len(request.state),
            config.max_options_per_row,
            config.max_row_tokens,
        )
        rows += [(request.state, row) for row in layout]
        per_request.append(len(request.options))
    return rows, per_request


def pack_rows(
    rows: list[tuple[list[int], Row]], config: FridaConfig
) -> PackedBatch:
    width = max(len(state) + len(row.ids) for state, row in rows)
    width = -(-width // config.align) * config.align
    count = len(rows)
    input_ids = np.full((count, width), config.pad_token_id, dtype=np.int64)
    buckets = np.zeros((count, width, width), dtype=np.uint8)
    allowed = np.zeros((count, width, width), dtype=bool)
    spans: list[tuple[int, int, int]] = []
    lengths: list[int] = []
    for index, (state, row) in enumerate(rows):
        state_len = len(state)
        length = state_len + len(row.ids)
        lengths.append(length)
        input_ids[index, :state_len] = state
        input_ids[index, state_len:length] = row.ids
        positions = np.zeros(width, dtype=np.int64)
        positions[:state_len] = np.arange(state_len)
        positions[state_len:length] = row.positions
        buckets[index] = relative_buckets(
            positions, positions, config.num_buckets, config.max_distance
        )
        mask = allowed[index]
        mask[:state_len, :state_len] = True
        for start, end in row.questions:
            mask[state_len + start : state_len + end, :state_len] = True
            mask[
                state_len + start : state_len + end,
                state_len + start : state_len + end,
            ] = True
        for start, end, question_start, question_end in row.options:
            mask[state_len + start : state_len + end, :state_len] = True
            mask[
                state_len + start : state_len + end,
                state_len + question_start : state_len + question_end,
            ] = True
            mask[
                state_len + start : state_len + end,
                state_len + start : state_len + end,
            ] = True
            spans.append((index, state_len + start, state_len + end))
        padding = np.arange(length, width)
        mask[padding, padding] = True
    return PackedBatch(input_ids, buckets, allowed, _readout(spans), lengths)


__all__ = [
    "Candidate",
    "FridaConfig",
    "PackedBatch",
    "TextEncoder",
    "TokenizedRequest",
    "build_rows",
    "layout_rows",
    "mean_readout",
    "pack_rows",
    "relative_buckets",
    "tokenize",
]
