"""Optional completeness check against explicitly supplied required facts."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .checker import check_answer
from .normalize import canonical
from .text import extract_claims

if TYPE_CHECKING:
    from .semantic import SemanticVerifier


def check_answer_with_coverage(
    reference: str,
    answer: str,
    required_facts: Sequence[str],
    *,
    semantic: SemanticVerifier | None = None,
) -> dict:
    """Return the normal grounding report plus a separate coverage report.

    Each required fact must stand alone. Verify the checklist against the
    policy first, then verify each confirmed fact against the answer. Only
    count a fact as covered if its answer evidence is itself grounded.
    """
    if isinstance(required_facts, str) or not required_facts:
        raise ValueError("Provide at least one required fact as a sequence of strings.")
    facts = []
    seen = set()
    for fact in required_facts:
        if not isinstance(fact, str):
            raise ValueError("Each required fact must be a string.")
        fact = fact.strip()
        extracted = extract_claims(fact)
        if len(extracted) != 1 or extracted[0].text != fact or fact.endswith("?"):
            raise ValueError(f"Expected one standalone required assertion: {fact!r}")
        key = canonical(fact)
        if key in seen:
            raise ValueError(f"Duplicate required fact: {fact!r}")
        seen.add(key)
        facts.append(fact)

    report = check_answer(reference, answer, semantic=semantic)
    # Check policy facts first, independently, rather than joining them into
    # an artificial answer whose neighboring facts could satisfy a condition.
    policy_checks = [check_answer(reference, fact, semantic=semantic)["claims"][0]
                     for fact in facts]
    supported_spans = [(c["answer_start"], c["answer_end"])
                       for c in report["claims"] if c["verdict"] == "SUPPORTED"]
    rows = []
    for fact, policy in zip(facts, policy_checks):
        item = {"fact": fact, "policy_check": policy, "answer_check": None}
        if policy["verdict"] != "SUPPORTED":
            item.update(status="UNVERIFIED_REQUIRED_FACT",
                        reason="The policy did not establish this checklist fact.")
        else:
            found = check_answer(answer, fact, semantic=semantic)["claims"][0]
            item["answer_check"] = found
            verdict = found["verdict"]
            if verdict == "SUPPORTED":
                # An assertion in the answer is not proof merely because it
                # repeats a required fact; it must have passed grounding too.
                grounded = any(start <= found["evidence_start"]
                               and found["evidence_end"] <= end
                               for start, end in supported_spans)
                item.update(status="COVERED" if grounded else "NEEDS_REVIEW",
                            reason="The answer contains grounded evidence for this fact." if grounded
                            else "The fact was found, but its containing answer claim was not confirmed as grounded.")
            elif verdict == "CONTRADICTED":
                item.update(status="CONTRADICTED",
                            reason="The answer conflicts with this policy-verified required fact.")
            elif verdict == "UNSUPPORTED":
                item.update(status="NOT_FOUND",
                            reason="No evidence for this fact was found in the answer; a paraphrase may have been missed.")
            else:
                item.update(status="NEEDS_REVIEW",
                            reason="Related or conflicting answer text makes coverage uncertain.")
        rows.append(item)

    counts = Counter(item["status"] for item in rows)
    report["coverage"] = {
        "total": len(rows),
        "policy_verified": len(rows) - counts["UNVERIFIED_REQUIRED_FACT"],
        "counts": dict(sorted(counts.items())),
        "facts": rows,
    }
    return report
