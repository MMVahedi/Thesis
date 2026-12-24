"""Few-shot prompt construction and answer parsing for the ICL coverage experiment.

Prompts are chat-message lists (``[{"role": ..., "content": ...}, ...]``) built
deterministically from an ordered demonstration set and one query.  The hidden
primitive functions of the task are never shown in the prompt; only the
demonstration lines and the query line appear.

Formats
-------
Direct (``ICLAnswerFormat.DIRECT``)::

    A B C -> D
    E F G -> H
    A B D ->

Chain-of-thought (``ICLAnswerFormat.COT``) shows the intermediate primitive
output(s) in parentheses before the final answer (for structures that produce
intermediates)::

    A B C -> (F) D
    E F G -> (H) I
    A B D ->
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from compgen.runners.llm_icl_coverage.config import ICLAnswerFormat

DIRECT_INSTRUCTION = (
    "You will be shown examples of a hidden rule that maps input symbols to "
    "an output symbol. Infer the rule from the examples and answer with the "
    "output symbol only."
)
COT_INSTRUCTION = (
    "You will be shown examples of a hidden rule that maps input symbols to "
    "an output symbol. Some examples list intermediate symbols in parentheses "
    "before the final output. Infer the rule from the examples and answer "
    "with the output symbol only."
)


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record[name]
    return getattr(record, name)


def format_inputs(inputs: Sequence[str]) -> str:
    """Serialize input tokens into the space-separated prompt form."""
    return " ".join(str(token) for token in inputs)


def format_demonstration(record: Any, answer_format: ICLAnswerFormat) -> str:
    """Render one demonstration record as a single prompt line."""
    _validate_format(answer_format)
    inputs = _field(record, "inputs")
    output = _field(record, "output")
    line = f"{format_inputs(inputs)} ->"
    if answer_format is ICLAnswerFormat.COT:
        intermediates = tuple(_field(record, "intermediates") or ())
        if intermediates:
            line += f" ({format_inputs(intermediates)})"
    return f"{line} {output}"


def format_query(inputs: Sequence[str]) -> str:
    """Render the query line (same answer prompt in both formats)."""
    return f"{format_inputs(inputs)} ->"


def _validate_format(answer_format: ICLAnswerFormat) -> None:
    if not isinstance(answer_format, ICLAnswerFormat):
        raise TypeError(
            "answer_format must be an ICLAnswerFormat enum member, not "
            f"{type(answer_format).__name__}"
        )


def render_prompt(
    demonstrations: Sequence[Any],
    query_inputs: Sequence[str],
    answer_format: ICLAnswerFormat,
) -> List[Dict[str, str]]:
    """Build the chat messages for one evaluation query.

    Returns ``[{"role": "system", ...}, {"role": "user", ...}]`` where the user
    message lists every demonstration in the supplied order followed by the
    query line.  Deterministic for identical inputs.
    """
    _validate_format(answer_format)
    instruction = (
        COT_INSTRUCTION
        if answer_format is ICLAnswerFormat.COT
        else DIRECT_INSTRUCTION
    )
    lines = [
        format_demonstration(record, answer_format) for record in demonstrations
    ]
    lines.append(format_query(query_inputs))
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": "\n".join(lines)},
    ]


@dataclass(frozen=True)
class ParsedAnswer:
    """Result of parsing a model completion for the final output symbol."""

    answer: Optional[str]
    unparseable: bool


def parse_answer(completion: Optional[str], tokens: Sequence[str]) -> ParsedAnswer:
    """Extract the final output symbol from a model completion.

    If the completion contains the answer prompt delimiter ``->`` (e.g. the
    model echoed the query or several prompt lines), only the text after the
    last delimiter is examined.  The completion is scanned from the end for a
    character belonging to the task's token set; that symbol is returned.  A
    completion with no token from the alphabet is reported as ``unparseable``
    (and should be scored incorrect by the caller).
    """
    if completion is None:
        return ParsedAnswer(answer=None, unparseable=True)
    text = str(completion)
    if "->" in text:
        text = text.rsplit("->", 1)[1]
    alphabet = set(str(token) for token in tokens)
    for char in reversed(text):
        if char in alphabet:
            return ParsedAnswer(answer=char, unparseable=False)
    return ParsedAnswer(answer=None, unparseable=True)
