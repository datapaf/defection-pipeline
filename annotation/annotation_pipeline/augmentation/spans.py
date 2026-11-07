"""Code edits that keep defect-tag spans aligned with the edited code."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from ..defect_tags import DefectTagParseError, parse_defect_spans


class AugmentationError(ValueError):
    pass


@dataclass(frozen=True)
class Span:
    kind: str  # RWRT | RM | INSRT
    start: int
    end: int


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    text: str


@dataclass
class AnnotatedCode:
    code: str
    spans: List[Span]

    @classmethod
    def from_row(cls, *, annotated_sample: str, model_output: str) -> "AnnotatedCode":
        code = _normalize(model_output)
        annotated = _normalize(annotated_sample or model_output)
        try:
            parsed = parse_defect_spans(annotated, code)
        except DefectTagParseError as exc:
            raise AugmentationError(f"cannot parse defect tags: {exc}") from exc
        return cls(code=code, spans=[Span(s.kind, s.start, s.end) for s in parsed])

    @property
    def has_eof_insert(self) -> bool:
        return any(s.kind == "INSRT" and s.start == s.end == len(self.code) for s in self.spans)

    def insertion_allowed(self, pos: int) -> bool:
        """Inserted text at ``pos`` must not land inside a defect span."""
        if pos == len(self.code) and self.has_eof_insert:
            return False
        return not any(s.start < pos < s.end for s in self.spans if s.kind != "INSRT")

    def apply(self, edits: Sequence[Edit]) -> "AnnotatedCode":
        ordered = sorted(edits, key=lambda e: (e.start, e.end))
        for prev, cur in zip(ordered, ordered[1:]):
            if cur.start < prev.end or cur.start == prev.start:
                raise AugmentationError("overlapping edits")
        new_code = _apply_edits(self.code, ordered)
        new_spans: List[Span] = []
        for span in self.spans:
            if span.kind == "INSRT" and span.start == span.end == len(self.code):
                new_spans.append(Span("INSRT", len(new_code), len(new_code)))
                continue
            start = _map_pos(span.start, ordered, side="start")
            if span.kind == "INSRT":
                end = start + 1
            else:
                end = _map_pos(span.end, ordered, side="end")
            if end <= start:
                raise AugmentationError("edit collapsed a defect span")
            new_spans.append(Span(span.kind, start, end))
        for prev, cur in zip(new_spans, new_spans[1:]):
            if cur.start < prev.end:
                raise AugmentationError("edit made defect spans overlap")
        return AnnotatedCode(code=new_code, spans=new_spans)

    def render(self) -> str:
        if not self.spans:
            return self.code
        out: List[str] = []
        cursor = 0
        for index, span in enumerate(self.spans):
            out.append(self.code[cursor : span.start])
            tag = f"{index}_{span.kind}"
            out.append(f"<{tag}>{self.code[span.start:span.end]}</{tag}>")
            cursor = span.end
        out.append(self.code[cursor:])
        return "".join(out)

    def validate(self) -> None:
        """Ensure the rendered tags round-trip through the annotation parser."""
        rendered = self.render()
        try:
            parsed = parse_defect_spans(rendered, self.code)
        except DefectTagParseError as exc:
            raise AugmentationError(f"augmented tags do not round-trip: {exc}") from exc
        got: List[Tuple[str, int, int]] = [(s.kind, s.start, s.end) for s in parsed]
        want = [(s.kind, s.start, s.end) for s in self.spans]
        if got != want:
            raise AugmentationError("augmented tags do not round-trip")


def _normalize(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


def _apply_edits(code: str, edits: Sequence[Edit]) -> str:
    out: List[str] = []
    cursor = 0
    for edit in edits:
        out.append(code[cursor : edit.start])
        out.append(edit.text)
        cursor = edit.end
    out.append(code[cursor:])
    return "".join(out)


def _map_pos(pos: int, edits: Sequence[Edit], *, side: str) -> int:
    """Map an old boundary position to the new code.

    A span start sitting exactly at an insertion point moves after the inserted
    text and a span end stays before it, so inserted text never joins a span.
    """
    delta = 0
    for edit in edits:
        new_start = edit.start + delta
        if pos < edit.start:
            break
        if edit.start == edit.end:
            if pos == edit.start:
                return new_start + (len(edit.text) if side == "start" else 0)
            delta += len(edit.text)
            continue
        if pos == edit.start:
            return new_start
        if pos < edit.end:
            return new_start if side == "start" else new_start + len(edit.text)
        delta += len(edit.text) - (edit.end - edit.start)
    return pos + delta


def line_starts(code: str) -> List[int]:
    starts = [0]
    for index, ch in enumerate(code):
        if ch == "\n":
            starts.append(index + 1)
    return starts


def line_indent(code: str, line_start: int) -> str:
    end = line_start
    while end < len(code) and code[end] in " \t":
        end += 1
    return code[line_start:end]

