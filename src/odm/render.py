"""Binary decision-request rendering (task 2.1, R2.1).

A sample is state + question + two options with single-token codes A/B.
The model is read out at the position after ANSWER_PREFIX, so the codes are
checked as they appear there (" A", " B" with a leading space by default).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

ANSWER_CODES = ("A", "B")
ANSWER_PREFIX = "Answer:"
CODE_SEPARATOR = " "  # text between ANSWER_PREFIX and the code token


class TokenizerCheckError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sample:
    id: str
    task: str
    group_id: str
    state_text: str
    question: str
    options: tuple
    answer_idx: int
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.options) != len(ANSWER_CODES):
            raise ValueError(f"binary sample needs {len(ANSWER_CODES)} options, got {len(self.options)}")
        if self.answer_idx not in range(len(self.options)):
            raise ValueError(f"answer_idx {self.answer_idx} out of range")
        if not self.group_id:
            raise ValueError("group_id is required for group-based splitting")

    def to_json(self) -> str:
        d = asdict(self)
        d["options"] = list(self.options)
        return json.dumps(d, sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Sample":
        d = json.loads(line)
        d["options"] = tuple(d["options"])
        return cls(**d)


def render_prompt(sample: Sample) -> str:
    lines = ["State:", sample.state_text.strip(), "", f"Question: {sample.question.strip()}", "Options:"]
    lines += [f"{code}. {opt}" for code, opt in zip(ANSWER_CODES, sample.options)]
    lines.append(ANSWER_PREFIX)
    return "\n".join(lines)


def render(sample: Sample) -> dict:
    return {
        "id": sample.id,
        "prompt": render_prompt(sample),
        "options": list(ANSWER_CODES),
        "answer_idx": sample.answer_idx,
        "group_id": sample.group_id,
    }


def code_token_ids(encode: Callable[[str], Sequence[int]],
                   codes: Sequence[str] = ANSWER_CODES,
                   separator: str = CODE_SEPARATOR) -> list[int]:
    """Return one token id per code, or raise if any code is not exactly one token.

    `encode` must not add special tokens, e.g.
    lambda s: tok.encode(s, add_special_tokens=False).
    The code is encoded in context (after ANSWER_PREFIX) and the prefix tokens
    stripped, because many BPE tokenizers merge the leading space.
    """
    prefix_ids = list(encode(ANSWER_PREFIX))
    ids = []
    for code in codes:
        full = list(encode(ANSWER_PREFIX + separator + code))
        if full[: len(prefix_ids)] != prefix_ids:
            raise TokenizerCheckError(f"tokenizer merges '{ANSWER_PREFIX}' with code {code!r}")
        rest = full[len(prefix_ids):]
        if len(rest) != 1:
            raise TokenizerCheckError(f"code {code!r} is {len(rest)} tokens after the prefix: {rest}")
        ids.append(rest[0])
    if len(set(ids)) != len(ids):
        raise TokenizerCheckError(f"codes map to duplicate token ids: {ids}")
    return ids
