"""Lightweight, offset-preserving document and answer segmentation."""
from __future__ import annotations

from dataclasses import dataclass
import re


HEADING = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
END = re.compile(r"[.!?]+[\"”’']*(?=\s|$)")
ABBREVIATION = re.compile(r"\b(?:mr|mrs|ms|dr|prof|e\.g|i\.e|a\.m|p\.m|etc|vs)\.$", re.I)
CONJUNCTION = re.compile(r"(?:,?\s+\b(?:and|but)\b\s+|;\s+)", re.I)
# A deliberately small finite-verb vocabulary for conservative clause splits.
# Requiring an explicit subject avoids splitting noun lists and shared predicates.
FINITE = (r"is|are|was|were|has|have|can|cannot|may|must|should|will|do|does|"
          r"receive[sd]?|provide[sd]?|include[sd]?|pay[s]?|offer[s]?|cost[s]?|"
          r"require[s]?|expire[s]?|cover[s]?|allow[s]?|remain[s]?|issue[s]?|"
          r"send[s]?|accept[s]?|process(?:es)?|conduct[s]?|earn[s]?|work[s]?|"
          r"return[s]?|charge[s]?|reimburse[s]?")
CLAUSE = re.compile(rf"^[\w’'\-]+(?:\s+[\w’'\-]+){{0,5}}\s+(?:{FINITE})\b", re.I)
DEPENDENT = re.compile(r"\b(?:if|unless|when|where|while|although|provided that|subject to|whether|only|except|as long as|because|who|whose|which|that)\b", re.I)


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int
    section: str | None
    paragraph: int
    line_start: int
    line_end: int


@dataclass(frozen=True)
class Claim:
    text: str
    sentence: Span
    sentence_index: int
    start: int
    end: int


def _blocks(text: str):
    """Yield prose blocks. Maintain real newlines for evidence offsets."""
    section = None
    paragraph = 0
    start = end = None
    position = 0
    for line in text.splitlines(keepends=True):
        heading = HEADING.match(line.rstrip("\r\n"))
        bullet = BULLET.match(line)
        if heading or not line.strip() or bullet:
            if start is not None:
                yield start, end, section, paragraph
                start = end = None
            paragraph += 1
            if heading:
                section = heading.group(1).rstrip("# ")
            elif bullet:
                start = position + bullet.end()
                end = position + len(line)
        else:
            if start is None:
                start = position
            end = position + len(line)
        position += len(line)
    if start is not None:
        yield start, end, section, paragraph


def sentences(text: str) -> list[Span]:
    """Keep exact slices, supporting wrapped paragraphs and Markdown bullets."""
    result = []
    for begin, end, section, paragraph in _blocks(text):
        block = text[begin:end]
        cursor = 0
        boundaries = []
        for match in END.finditer(block):
            if ABBREVIATION.search(block[cursor:match.end()]):
                # At the end of a block the final slice is still emitted below.
                continue
            boundaries.append(match.end())
            cursor = match.end()
        boundaries.append(len(block))
        cursor = 0
        for boundary in boundaries:
            raw = block[cursor:boundary]
            left = len(raw) - len(raw.lstrip())
            right = len(raw.rstrip())
            if right > left:
                a, b = begin + cursor + left, begin + cursor + right
                result.append(Span(text[a:b], a, b, section, paragraph,
                                   text.count("\n", 0, a) + 1,
                                   text.count("\n", 0, b - 1) + 1))
            cursor = boundary
    return result


def _independent_parts(text: str) -> list[str]:
    """Split only obvious independent clauses; preserve the original sentence.

    No reconstruction of a missing subject, no splitting dependent conditions.
    """
    if DEPENDENT.search(text) or text.rstrip().endswith("?"):
        return [text]
    parts = []
    cursor = 0
    for match in CONJUNCTION.finditer(text):
        left = text[cursor:match.start()].strip()
        right = text[match.end():].strip()
        if CLAUSE.match(left) and CLAUSE.match(right):
            parts.append(left.rstrip(",;"))
            cursor = match.end()
    if parts:
        parts.append(text[cursor:].strip())
        return parts
    return [text]


def extract_claims(answer: str) -> list[Claim]:
    claims = []
    for i, sentence in enumerate(sentences(answer), 1):
        cursor = sentence.start
        for part in _independent_parts(sentence.text):
            start = answer.index(part, cursor, sentence.end)
            end = start + len(part)
            claims.append(Claim(part, sentence, i, start, end))
            cursor = end
    return claims
