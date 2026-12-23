"""Deterministic comparisons. Similarity alone never establishes support."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
import re

from .normalize import canonical, is_quantity, normalize, quantity_slot


@dataclass(frozen=True)
class Decision:
    verdict: str
    code: str
    reason: str


QUALIFIER = re.compile(r"\b(?:only|unless|except|subject to|if|provided that|eligible|approved|authorized|at least|up to|before|after|where|without|not|no|all|every|guaranteed|exceptions?)\b", re.I)
RESTRICTION = re.compile(r"\b(?:only|unless|except|subject to|provided that|requires? approval|restricted to|limited to|not eligible)\b", re.I)
MODALS = {"must", "may", "can", "should", "will"}
NEGATIVE = {"not", "never"}
# Do-support and a few regular verb forms are normalized for comparing polarity,
# never as a blanket proof of equivalent meaning.
VERBS = {"carries": "carry", "rolls": "roll", "covers": "cover", "provides": "provide",
         "receives": "receive", "allows": "allow", "requires": "require",
         "asks": "ask", "accepts": "accept", "applies": "apply", "pays": "pay",
         "includes": "include", "needs": "need"}


def _quantity_mask(tokens: tuple[str, ...], *, any_unit: bool = False) -> tuple[str, ...]:
    return tuple("<quantity>" if any_unit and is_quantity(t) else
                 "<period>" if t.startswith("<period:") else quantity_slot(t)
                 for t in tokens)


def _limit_direction(tokens: tuple[str, ...], pos: int) -> str | None:
    prefix = tokens[max(0, pos - 3):pos]
    if prefix[-2:] in (("up", "to"), ("at", "most")) or prefix[-3:] == ("no", "more", "than") or prefix[-1:] in (("within",), ("maximum",)):
        return "max"
    if prefix[-2:] == ("at", "least") or prefix[-3:] == ("no", "less", "than") or prefix[-1:] == ("minimum",):
        return "min"
    return None


def _numeric(claim: tuple[str, ...], source: tuple[str, ...]) -> Decision | None:
    if _quantity_mask(claim, any_unit=True) != _quantity_mask(source, any_unit=True):
        return None
    changes = [(i, c, s) for i, (c, s) in enumerate(zip(claim, source)) if c != s]
    if not changes:
        return None
    if _quantity_mask(claim) != _quantity_mask(source):
        return Decision("NEEDS_REVIEW", "UNIT_CONFLICT", "The same rule uses different quantity types or units; their equivalence is not established.")
    for i, c, s in changes:
        if not (is_quantity(c) and is_quantity(s)):
            continue
        # Different excluded values can both be true (e.g. "does not
        # include 5 days" and "does not include 10 days").
        if set(source[max(0, i - 4):i]) & NEGATIVE:
            return Decision("NEEDS_REVIEW", "NEGATED_QUANTITY", "A quantity changes inside a negated assertion; its logical scope is uncertain.")
        direction = _limit_direction(source, i)
        c_value, s_value = Decimal(c.rsplit(":", 1)[1][:-1]), Decimal(s.rsplit(":", 1)[1][:-1])
        if (direction == "max" and c_value < s_value) or (direction == "min" and c_value > s_value):
            # A narrower allowed interval is not necessarily false. Don't claim
            # contradiction when the phrasing might describe a valid subset.
            return Decision("NEEDS_REVIEW", "NARROWER_LIMIT", "The stated limit is narrower than the reference; the intended meaning needs review.")
    return Decision("CONTRADICTED", "NUMERIC_CONFLICT", "Aligned policy wording contains a different quantity, cap, deadline or frequency.")


def _polarity(tokens: tuple[str, ...]) -> tuple[tuple[str, ...], bool, str | None]:
    negative = any(t in NEGATIVE for t in tokens)
    modality = next((t for t in tokens if t in MODALS), None)
    rest = tuple(VERBS.get(t, t) for t in tokens if t not in NEGATIVE | MODALS | {"do", "does"})
    return rest, negative, modality


def _negation(claim: tuple[str, ...], source: tuple[str, ...]) -> Decision | None:
    c, c_neg, c_modal = _polarity(claim)
    s, s_neg, s_modal = _polarity(source)
    if c != s or c_neg == s_neg or len(c) < 2:
        return None
    if sum(t in NEGATIVE for t in claim + source) != 1:
        return None
    # An opposite modal permission/prohibition is meaningful; "should not"
    # versus "may" is advisory and too ambiguous for contradiction.
    if c_modal != s_modal and ({c_modal, s_modal} - {"can", "may", "must"}):
        return None
    # Modal negation can have different scopes: e.g. "not necessarily".
    if set(claim + source) & {"necessarily", "automatically", "always", "all", "every", "only"}:
        return None
    # Only aligned single-scope sentences are candidates for this rule. A
    # polarity flip somewhere in a compound sentence isn't enough.
    if set(claim + source) & {"and", "or", "but", "unless", "if", "except", "because", "without"}:
        return None
    return Decision("CONTRADICTED", "NEGATION_CONFLICT", "The same aligned assertion reverses an explicit negation or prohibition.")


def _obligation(text: str) -> tuple[str, str] | None:
    # A small generic rule for explicit approval requirements. Keep the entire
    # subject and subsequent action, so unrelated approvals can't align.
    match = re.fullmatch(r"(.+?)\s+(must obtain|must get|must receive|do not need|does not need|need not obtain)\s+(.+?\bapproval\b.*)", normalize(text))
    if match:
        return (match[1] + " " + match[3], "optional" if "not" in match[2] else "required")
    return None


def _modal(claim: tuple[str, ...], source: tuple[str, ...]) -> Decision | None:
    c, c_neg, c_mod = _polarity(claim)
    s, s_neg, s_mod = _polarity(source)
    if c == s and c_neg == s_neg and c_mod != s_mod and c_mod and s_mod:
        return Decision("NEEDS_REVIEW", "MODALITY_CHANGED", "The wording changes a permission, obligation, recommendation or guarantee.")
    return None


def _qualifiers(claim: tuple[str, ...], source: tuple[str, ...]) -> Decision | None:
    matcher = SequenceMatcher(None, source, claim, autojunk=False)
    if matcher.ratio() < 0.67:
        return None
    changed = []
    for tag, i, j, k, l in matcher.get_opcodes():
        if tag != "equal":
            changed.extend(source[i:j])
            changed.extend(claim[k:l])
    if QUALIFIER.search(" ".join(changed)):
        return Decision("NEEDS_REVIEW", "QUALIFIER_CHANGED", "A close passage has an eligibility condition or restriction that was added, omitted or changed in the claim.")
    return None


def compare(claim_text: str, source_text: str, claim: tuple[str, ...], source: tuple[str, ...]) -> Decision | None:
    """Compare aligned text and quantities. Return None when no rule decides."""
    if normalize(claim_text) == normalize(source_text):
        return Decision("SUPPORTED", "EXACT_MATCH", "The claim matches the source sentence.")
    if claim == source:
        return Decision("SUPPORTED", "NORMALIZED_MATCH", "The claim matches after controlled phrase, number or unit normalization.")
    numeric = _numeric(claim, source)
    if numeric:
        return numeric
    negation = _negation(claim, source)
    if negation:
        return negation
    c_ob, s_ob = _obligation(claim_text), _obligation(source_text)
    if c_ob and s_ob and c_ob[0] == s_ob[0] and c_ob[1] != s_ob[1]:
        return Decision("CONTRADICTED", "OBLIGATION_CONFLICT", "The same approval requirement is stated as unnecessary in the claim.")
    return _modal(claim, source) or _qualifiers(claim, source)


def scope_reference(text: str, *, preceding: bool) -> bool:
    """Recognize explicit restrictions that refer to neighboring rules."""
    pointer = (r"\b(?:following|below|next|this|these|such)\b" if preceding else
               r"\b(?:this|these|such|above|that)\b")
    return bool(RESTRICTION.search(text) and re.search(pointer, text, re.I))
