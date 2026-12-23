"""Hybrid evidence retrieval and a conservative NLI fallback.

Scores are not calibrated probabilities. This module may resolve an
abstention, but never silently overwrite a definitive deterministic result.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from .normalize import canonical, is_quantity, NUMBERS
from .retrieval import EvidenceIndex
from .rules import Decision, scope_reference
from .runtime import SemanticBackend, NLIScores
from .text import Claim, Span


# Deliberately fixed, conservative thresholds. The evaluation protocol
# documents which data can inform these values.
MIN_DENSE = 0.40
MIN_LEXICAL = 0.35
SUPPORT_FORWARD = 0.90
SUPPORT_REVERSE = 0.80
ONE_WAY_FORWARD = 0.985
ONE_WAY_DENSE = 0.70
ONE_WAY_LEXICAL = 0.30
CONTRADICTION_FORWARD = 0.95
CONTRADICTION_REVERSE = 0.90
CONTRADICTION_DENSE = 0.52
CONTRADICTION_COVERAGE = 0.50

# Explicit Phase 1.1 uncertainty is evidence of a real risk, not a reason
# to ask a less reliable model to override the warning.
PROTECTED = frozenset({
    "QUESTION", "SOURCE_CONFLICT", "CONTEXT_QUALIFIER", "UNIT_CONFLICT",
    "NARROWER_LIMIT", "NEGATED_QUANTITY", "MODALITY_CHANGED", "QUALIFIER_CHANGED",
})

SCOPE_MARKERS = {
    "condition": r"\b(?:if|unless|when|provided|subject to|as long as|depends? on|contingent on|provided that)\b",
    "exclusive": r"\b(?:only|solely|alone|just|exclusively|restricted to|limited to|sole)\b",
    "exception": r"\b(?:except|excluding|other than|exception)\b",
    "before": r"\b(?:before|prior to|ahead of|in advance|preceding|first)\b",
    "after": r"\b(?:after|following|next|once|subsequent to)\b",
    "maximum": r"\b(?:up to|at most|maximum|no more than|capped|cannot exceed)\b",
    "minimum": r"\b(?:at least|minimum|no less than|not less than)\b",
    "mandatory": r"\b(?:must|required|requires?|need[s]? to|have to|has to|mandatory|necessary|obliged)\b",
    "eligibility": r"\b(?:eligible|qualifying|approved|authorized|qualify)\b",
    "universal": r"\b(?:all|every|any|each|regardless|always|automatically)\b",
}
# Remaining punctuation-linked clauses were not decomposed by Phase 1.1.
# Treat them as unresolved rather than accepting a model's blanket verdict.
UNSPLIT_COMPOUND = re.compile(r"(?:,\s*(?:and|but)\s+|;\s+)", re.I)
ANAPHORIC = re.compile(r"\b(?:the pause|the interval|the change|the same|a later|this rule|these rules|such requests?|the above|the following (?:rule|condition|allowance|window|requirement))\b", re.I)
NEGATIVE = re.compile(r"\b(?:not|never|no|without|cannot|can't|mustn't|doesn't|don't|prohibited|forbidden|non-refundable|excluded|ineligible|unavailable|forfeits?)\b", re.I)


def _scope_markers(text: str) -> set[str]:
    return {key for key, pattern in SCOPE_MARKERS.items() if re.search(pattern, text, re.I)}


def _quantities(text: str) -> tuple[str, ...]:
    """Keep value, unit, frequency and order; never ignore a changed number.

    Canonical tokens already handle several exact conversions. Unknown bare
    numbers and dates remain explicit tokens, so unsupported conversions
    cause abstention rather than a model overriding the discrepancy.
    """
    values = []
    for token in canonical(text):
        if is_quantity(token) or token.startswith("<period:"):
            values.append(token)
        elif token.isdecimal():
            values.append(f"number:{int(token)}")
        elif token in NUMBERS:
            values.append(f"number:{NUMBERS[token]}")
    return tuple(values)


def _opposed(claim: str, source: str) -> bool:
    """Only use NLI contradiction for overt opposition, not mere difference."""
    return bool(NEGATIVE.search(claim)) != bool(NEGATIVE.search(source))


@dataclass(frozen=True)
class Retrieved:
    indices: tuple[int, ...]
    span: Span
    lexical: float
    coverage: float
    dense: float


@dataclass(frozen=True)
class SemanticResolution:
    decision: Decision | None
    evidence: Span | None
    details: dict
    alternatives: tuple[dict, ...] = ()


class SemanticVerifier:
    """One loaded backend can be reused across many policy checks."""

    def __init__(self, backend: SemanticBackend):
        self.backend = backend
        self._reference: str | None = None
        self._keys = ()
        self._vectors = None

    def _prepare(self, index: EvidenceIndex) -> None:
        if self._reference == index.reference:
            return
        self._keys = tuple(entry[0] for entry in index.entries)
        self._vectors = self.backend.embed([index.location(key).text for key in self._keys])
        self._reference = index.reference

    def retrieve(self, claim: str, index: EvidenceIndex) -> list[Retrieved]:
        self._prepare(index)
        query = self.backend.embed([claim])[0]
        dense_scores = self._vectors @ query
        dense = {key: float(score) for key, score in zip(self._keys, dense_scores)}
        lexical = {candidate.indices: candidate for candidate in index.rank(claim)}
        # Preserve both ranking channels instead of allowing one to dominate.
        # At most 5+3 lexical and 5+3 dense candidates; deduplicate exact spans.
        lex_keys = list(lexical)
        dense_keys = sorted(self._keys, key=lambda key: (-dense[key], len(key), key))
        keys = list(dict.fromkeys(
            [key for key in lex_keys if len(key) == 1][:5]
            + [key for key in lex_keys if len(key) > 1][:3]
            + [key for key in dense_keys if len(key) == 1][:5]
            + [key for key in dense_keys if len(key) > 1][:3]
        ))
        out = []
        # Windows locate context but cannot themselves establish a verdict.
        # Add their individual sentences to the bounded candidate pool.
        keys = list(dict.fromkeys((i,) for key in keys for i in key))
        for key in keys:
            score = lexical[key].score if key in lexical else 0.0
            coverage = lexical[key].coverage if key in lexical else 0.0
            if dense[key] >= MIN_DENSE or score >= MIN_LEXICAL:
                span = index.location(key)
                if not any(index.spans[i].text.rstrip().endswith("?") for i in key):
                    out.append(Retrieved(key, span, score, coverage, dense[key]))
        return sorted(out, key=lambda c: (-c.dense, -c.lexical, c.indices))

    @staticmethod
    def _scope_safe(candidate: Retrieved, claim: Claim, index: EvidenceIndex,
                    answer_forms: dict[int, tuple[str, ...]]) -> bool:
        # A model cannot safely establish an antecedent from an isolated,
        # referential sentence. General multi-sentence inference is deferred.
        if ANAPHORIC.search(candidate.span.text) and not ANAPHORIC.search(claim.text):
            return False
        # Recognize common explicit restrictions preserved by a paraphrase.
        source_markers = _scope_markers(candidate.span.text)
        claim_markers = _scope_markers(claim.text)
        if source_markers - claim_markers:
            return False
        # Strengthening a permission, universal claim or exclusive rule
        # is not licensed by a related passage.
        if (claim_markers - source_markers) & {"mandatory", "universal", "exclusive"}:
            return False
        for i in candidate.indices:
            for j, neighbor in index.adjacent(i):
                if j not in candidate.indices and scope_reference(neighbor.text, preceding=j < i):
                    if answer_forms.get(claim.sentence_index + (j - i)) != index.forms[j]:
                        return False
        return True

    def resolve(self, claim: Claim, index: EvidenceIndex, answer_forms: dict[int, tuple[str, ...]],
                baseline_verdict: str, baseline_code: str) -> SemanticResolution:
        info = {"baseline_verdict": baseline_verdict, "baseline_reason_code": baseline_code}
        if baseline_verdict in {"SUPPORTED", "CONTRADICTED"} or baseline_code in PROTECTED:
            return SemanticResolution(None, None, {**info, "status": "PRESERVED"})
        if UNSPLIT_COMPOUND.search(claim.text):
            return SemanticResolution(None, None, {**info, "status": "UNSPLIT_COMPOUND"})
        candidates = self.retrieve(claim.text, index)
        # A low-relevance contradiction from a generic NLI classifier is not
        # a source conflict. The scoring gate below requires lexical and dense
        # anchors as well as explicit opposition and reverse contradiction.
        if not candidates:
            return SemanticResolution(None, None, {**info, "status": "NO_RELEVANT_CANDIDATES", "candidate_count": 0})
        # Classify only the strongest single candidate, and close runners-up
        # for conflict detection. Do not cherry-pick an unrelated sentence
        # with an inflated NLI score from a long candidate list.
        anchor = candidates[0]
        candidates = [c for c in candidates[:5] if c.dense >= anchor.dense - 0.08]
        forward = self.backend.nli([(c.span.text, claim.text) for c in candidates])
        signature = _quantities(claim.text)
        promising = []
        blocked = []
        for candidate, score in zip(candidates, forward):
            if score is None:
                continue
            if score.entailment >= SUPPORT_FORWARD:
                if signature != _quantities(candidate.span.text):
                    blocked.append("QUANTITY_ALIGNMENT")
                elif not self._scope_safe(candidate, claim, index, answer_forms):
                    blocked.append("SCOPE_ALIGNMENT")
                else:
                    promising.append((candidate, score, "SUPPORTED"))
            elif (score.contradiction >= CONTRADICTION_FORWARD
                  and candidate.dense >= CONTRADICTION_DENSE
                  and candidate.coverage >= CONTRADICTION_COVERAGE
                  and signature == _quantities(candidate.span.text)
                  and _opposed(claim.text, candidate.span.text)
                  and not ANAPHORIC.search(candidate.span.text)):
                # Do not let an unsupported baseline be changed to contradiction
                # on generic topic proximity; its polarity must explicitly clash.
                promising.append((candidate, score, "CONTRADICTED"))
        reverse = self.backend.nli([(claim.text, c.span.text) for c, _, _ in promising]) if promising else []
        confirmed = []
        for (candidate, score, verdict), back in zip(promising, reverse):
            if back is None:
                continue
            minimum = SUPPORT_REVERSE if verdict == "SUPPORTED" else CONTRADICTION_REVERSE
            reverse_score = back.entailment if verdict == "SUPPORTED" else back.contradiction
            if reverse_score < minimum:
                # True entailment need not be symmetric: a policy can state
                # more detail than the claim. Permit one-way entailment only
                # for exceptionally strong forward scores on highly aligned,
                # polarity-compatible single evidence, with no reverse
                # contradiction and all quantity/scope checks passed.
                one_way = (verdict == "SUPPORTED" and score.entailment >= ONE_WAY_FORWARD
                           and candidate.dense >= ONE_WAY_DENSE and candidate.lexical >= ONE_WAY_LEXICAL
                           and back.contradiction <= 0.10
                           and not _opposed(claim.text, candidate.span.text))
                if not one_way:
                    blocked.append("REVERSE_ALIGNMENT")
                    continue
            confirmed.append((candidate, score, back, verdict))
        # Prefer exact, short evidence for ties. Record the full candidate span,
        # not a reconstructed premise or a clipped quote.
        confirmed.sort(key=lambda item: (-min(item[1].entailment, item[2].entailment)
                                         if item[3] == "SUPPORTED"
                                         else -min(item[1].contradiction, item[2].contradiction),
                                         len(item[0].indices), item[0].indices))
        supports = [item for item in confirmed if item[3] == "SUPPORTED"]
        conflicts = [item for item in confirmed if item[3] == "CONTRADICTED"]
        info.update(candidate_count=len(candidates), blocked=sorted(set(blocked)))
        if supports and conflicts:
            # In this case preserve uncertainty, even if the lexical fallback
            # originally found no sufficiently related evidence.
            return SemanticResolution(Decision("NEEDS_REVIEW", "SEMANTIC_SOURCE_CONFLICT", "Strong semantic evidence points in opposite directions."),
                                      supports[0][0].span, {**info, "status": "CONFLICT"},
                                      tuple({"verdict": "CONTRADICTED", **asdict(item[0].span)} for item in conflicts))
        # A lower-ranked match can veto a conflict, but must not substitute
        # for unresolved, better-aligned evidence.
        primary = next((item for item in confirmed if item[0].indices == anchor.indices), None)
        if primary:
            candidate, score, back, verdict = primary
            decision = (Decision("SUPPORTED", "SEMANTIC_ENTAILMENT", "Retrieved evidence strongly entails the claim, with alignment, quantity and local scope safeguards.")
                        if verdict == "SUPPORTED" else
                        Decision("CONTRADICTED", "SEMANTIC_CONTRADICTION", "Strong bidirectional contradiction with a relevant policy passage and explicit polarity opposition."))
            return SemanticResolution(decision, candidate.span, {**info, "status": "RESOLVED",
                                      "lexical_score": round(candidate.lexical, 4),
                                      "dense_similarity": round(candidate.dense, 4),
                                      "forward": asdict(score), "reverse": asdict(back),
                                      "entailment_gate": ("strong_one_way" if verdict == "SUPPORTED" and back.entailment < SUPPORT_REVERSE
                                                            else "bidirectional")})
        # Expose strongest observed score as a diagnostic, never as proof.
        best = max((s for s in forward if s is not None), key=lambda s: s.entailment, default=None)
        return SemanticResolution(None, None, {**info, "status": "ABSTAINED",
                                               "primary_evidence": anchor.span.text,
                                               "best_forward_entailment": best.entailment if best else None})
