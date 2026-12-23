"""Claim-level grounding orchestrator; retrieval and verification are separate."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from .normalize import canonical
from .retrieval import EvidenceIndex
from .rules import Decision, compare, scope_reference
from .text import Claim, Span, extract_claims, sentences
if TYPE_CHECKING:
    from .semantic import SemanticVerifier


TOP_K = 5
WINDOW_K = 3
MIN_COVERAGE = 0.42
MIN_RELEVANCE = 0.30


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: str
    evidence: str | None
    section: str | None
    reason: str
    reason_code: str
    sentence_index: int
    source_sentence: str
    answer_start: int
    answer_end: int
    sentence_start: int
    sentence_end: int
    evidence_start: int | None = None
    evidence_end: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    alternatives: list[dict] = field(default_factory=list)


def _result(claim: Claim, decision: Decision, evidence: Span | None = None,
            alternatives: list[dict] | None = None) -> ClaimResult:
    return ClaimResult(claim.text, decision.verdict, evidence.text if evidence else None,
                       evidence.section if evidence else None, decision.reason, decision.code,
                       claim.sentence_index, claim.sentence.text, claim.start, claim.end,
                       claim.sentence.start, claim.sentence.end,
                       evidence.start if evidence else None, evidence.end if evidence else None,
                       evidence.line_start if evidence else None, evidence.line_end if evidence else None,
                       alternatives or [])


def _context_guard(index: EvidenceIndex, i: int, claim: Claim,
                   answer_forms: dict[int, tuple[str, ...]], decision: Decision) -> tuple[Decision, Span]:
    """A matching sentence may depend on an adjacent eligibility restriction.

    Only an explicitly local pointer is checked; we do not infer arbitrary
    cross-references. If the neighboring answer repeats the same restriction,
    the claim can be evaluated in that supplied context.
    """
    if decision.verdict not in {"SUPPORTED", "CONTRADICTED"}:
        return decision, index.spans[i]
    for j, neighbor in index.adjacent(i):
        if not scope_reference(neighbor.text, preceding=j < i):
            continue
        adjacent_answer = answer_forms.get(claim.sentence_index + (j - i))
        if adjacent_answer != index.forms[j]:
            return (Decision("NEEDS_REVIEW", "CONTEXT_QUALIFIER",
                             "A neighboring policy sentence restricts this rule, but the answer does not explicitly preserve that restriction."),
                    index.location(tuple(range(min(i, j), max(i, j) + 1))))
    return decision, index.spans[i]


def _evaluate(claim: Claim, index: EvidenceIndex,
              answer_forms: dict[int, tuple[str, ...]]) -> ClaimResult:
    if claim.text.rstrip().endswith("?"):
        return _result(claim, Decision("NEEDS_REVIEW", "QUESTION", "A question is not a standalone factual assertion."))
    form = canonical(claim.text)
    ranked = index.rank(claim.text)
    # Check top single sentences and the constituents of top contextual
    # windows. Also include exact canonical matches even if they have few
    # distinctive retrieval terms. Source conflicts can therefore be surfaced.
    singles = [c for c in ranked if len(c.indices) == 1][:TOP_K]
    windows = [c for c in ranked if len(c.indices) > 1][:WINDOW_K]
    candidates = list(dict.fromkeys(i for candidate in singles + windows for i in candidate.indices))
    candidates.extend(i for i, f in enumerate(index.forms) if f == form and i not in candidates)
    found = []
    for i in candidates:
        span = index.spans[i]
        if span.text.rstrip().endswith("?"):
            continue
        decision = compare(claim.text, span.text, form, index.forms[i])
        if decision:
            decision, evidence = _context_guard(index, i, claim, answer_forms, decision)
            found.append((decision, evidence))
    supports = [(d, e) for d, e in found if d.verdict == "SUPPORTED"]
    conflicts = [(d, e) for d, e in found if d.verdict == "CONTRADICTED"]
    contextual = [(d, e) for d, e in found if d.code == "CONTEXT_QUALIFIER"]
    if supports and conflicts:
        return _result(claim, Decision("NEEDS_REVIEW", "SOURCE_CONFLICT", "Different aligned passages support and contradict the claim."),
                       supports[0][1], [{"verdict": d.verdict, **asdict(e)} for d, e in conflicts])
    if contextual and supports:
        # Prefer caution if a qualifying passage and an unconditional match
        # compete. Repetition doesn't establish which rule takes precedence.
        return _result(claim, *contextual[0], [{"verdict": d.verdict, **asdict(e)} for d, e in supports])
    if supports:
        return _result(claim, *supports[0])
    if conflicts:
        return _result(claim, *conflicts[0])
    if found:
        # A specific unresolved restriction is more useful than a generic
        # lexical candidate. Ranked order is preserved for ties.
        return _result(claim, *(contextual or found)[0])
    related = next((c for c in ranked if c.coverage >= MIN_COVERAGE and c.score >= MIN_RELEVANCE), None)
    if related:
        return _result(claim, Decision("NEEDS_REVIEW", "RELATED_UNRESOLVED",
                                      "Related text was found, but no deterministic rule established support or contradiction."),
                       index.location(related.indices))
    return _result(claim, Decision("UNSUPPORTED", "INSUFFICIENT_EVIDENCE",
                                  "No sufficiently related passage was identified. This does not prove the claim is false."))


def check_answer(reference: str, answer: str, *, semantic: SemanticVerifier | None = None) -> dict:
    """Evaluate candidate claims against a policy; semantic verification is opt-in."""
    if not reference.strip():
        raise ValueError("Reference must not be empty.")
    if not answer.strip():
        raise ValueError("Answer must not be empty.")
    index = EvidenceIndex(reference)
    if not index.spans:
        raise ValueError("Reference must contain at least one non-heading passage.")
    claims = extract_claims(answer)
    if not claims:
        raise ValueError("Answer must contain at least one claim.")
    answer_forms = {i: canonical(s.text) for i, s in enumerate(sentences(answer), 1)}
    results = []
    diagnostics = []
    for claim in claims:
        base = _evaluate(claim, index, answer_forms)
        if semantic is not None:
            resolution = semantic.resolve(claim, index, answer_forms, base.verdict, base.reason_code)
            diagnostics.append(resolution.details)
            if resolution.decision is not None:
                base = _result(claim, resolution.decision, resolution.evidence, list(resolution.alternatives))
        results.append(base)
    counts = Counter(result.verdict for result in results)
    known_bad = counts["UNSUPPORTED"] + counts["CONTRADICTED"]
    if counts["SUPPORTED"] and known_bad:
        overall = "PARTIALLY_SUPPORTED"
    elif counts["NEEDS_REVIEW"]:
        overall = "NEEDS_REVIEW"
    elif counts["SUPPORTED"] == len(results):
        overall = "SUPPORTED"
    elif counts["CONTRADICTED"]:
        overall = "CONTRADICTED"
    else:
        overall = "UNSUPPORTED"
    report = {"verdict": overall, "counts": dict(sorted(counts.items())),
              "claims": [asdict(result) for result in results]}
    if semantic is not None:
        report["mode"] = "hybrid"
        for item, details in zip(report["claims"], diagnostics):
            item["semantic"] = details
    return report
