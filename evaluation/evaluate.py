"""Re-run the checker against original sentence-level labels and a second policy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from grounding_checker import check_answer
from grounding_checker.text import sentences

HERE = Path(__file__).resolve().parent
LABELS = ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "MIXED", "NEEDS_REVIEW")


def read(path: str) -> str:
    return (HERE / path).read_text(encoding="utf-8")


def group_verdict(claims: list[dict]) -> str:
    values = {claim["verdict"] for claim in claims}
    if "SUPPORTED" in values and values & {"CONTRADICTED", "UNSUPPORTED"}:
        return "MIXED"
    if "NEEDS_REVIEW" in values:
        return "NEEDS_REVIEW"
    if "CONTRADICTED" in values:
        return "CONTRADICTED"
    if values == {"SUPPORTED"}:
        return "SUPPORTED"
    return "UNSUPPORTED"


def verify_traceability(reference: str, answer: str, report: dict) -> None:
    for item in report["claims"]:
        assert item["claim"] == answer[item["answer_start"]:item["answer_end"]]
        assert item["source_sentence"] == answer[item["sentence_start"]:item["sentence_end"]]
        if item["evidence"] is not None:
            start, end = item["evidence_start"], item["evidence_end"]
            assert item["evidence"] == reference[start:end]
            assert item["line_start"] == reference.count("\n", 0, start) + 1
            assert item["line_end"] == reference.count("\n", 0, end - 1) + 1
        for alternative in item["alternatives"]:
            assert alternative["text"] == reference[alternative["start"]:alternative["end"]]


def evaluate_case(reference: str, answer: str, gold: list[dict]) -> dict:
    report = check_answer(reference, answer)
    verify_traceability(reference, answer, report)
    groups = defaultdict(list)
    for claim in report["claims"]:
        groups[claim["sentence_index"]].append(claim)
    if sorted(groups) != list(range(1, len(gold) + 1)):
        raise ValueError("Predicted sentence indices do not match gold labels.")
    rows = []
    for i, g in enumerate(gold, 1):
        claims = groups[i]
        if any(c["source_sentence"] != g["claim"] for c in claims):
            raise ValueError(f"Sentence {i} differs from the labeled text.")
        rows.append({**g, "actual": group_verdict(claims), "reason_codes": [c["reason_code"] for c in claims]})
    return {"report": report, "rows": rows}


def metrics(rows: list[dict]) -> dict:
    matrix = Counter((row["expected"], row["actual"]) for row in rows)
    expected = Counter(row["expected"] for row in rows)
    actual = Counter(row["actual"] for row in rows)
    return {
        "total": len(rows),
        "exact": sum(matrix[label, label] for label in LABELS[:-1]),
        "review": actual["NEEDS_REVIEW"],
        "support_precision": [matrix["SUPPORTED", "SUPPORTED"], actual["SUPPORTED"]],
        "support_recall": [matrix["SUPPORTED", "SUPPORTED"], expected["SUPPORTED"]],
        "contradiction_recall": [matrix["CONTRADICTED", "CONTRADICTED"], expected["CONTRADICTED"]],
        "unsupported_recall": [matrix["UNSUPPORTED", "UNSUPPORTED"], expected["UNSUPPORTED"]],
        "mixed_recall": [matrix["MIXED", "MIXED"], expected["MIXED"]],
        "false_support": [row["id"] for row in rows if row["actual"] == "SUPPORTED" and row["expected"] != "SUPPORTED"],
        "matrix": {e: {a: matrix[e, a] for a in LABELS} for e in LABELS[:-1]},
    }


def print_metrics(name: str, rows: list[dict]) -> None:
    m = metrics(rows)
    print(f"\n{name} ({m['total']} original labeled sentences)")
    print("Expected -> Actual:", ", ".join(LABELS))
    for expected, counts in m["matrix"].items():
        print(f"{expected:14} {', '.join(str(v) for v in counts.values())}")
    print(f"Exact: {m['exact']}/{m['total']}; review: {m['review']}/{m['total']}")
    for metric in ("support_precision", "support_recall", "contradiction_recall", "unsupported_recall", "mixed_recall"):
        numerator, denominator = m[metric]
        print(f"{metric}: {numerator}/{denominator}")
    print("False support:", m["false_support"])
    for row in rows:
        if row["expected"] != row["actual"]:
            print(f"  {row['id']}: {row['expected']} -> {row['actual']}: {row['claim']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-output", action="store_true", help="Save new reports without modifying the Phase 1.0 baseline.")
    args = parser.parse_args()
    reference, answer = read("policy.md"), read("answer.txt")
    gold = json.loads(read("gold_labels.json"))
    saved = json.loads(read("checker_output.json"))["claims"]
    if [r["claim"] for r in saved] != [g["claim"] for g in gold]:
        raise ValueError("Stored baseline and original gold labels are misaligned.")
    baseline = [{**g, "actual": r["verdict"]} for g, r in zip(gold, saved)]
    development = evaluate_case(reference, answer, gold)
    ref2 = read("holdout/policy.md")
    holdout_cases = []
    for case in json.loads(read("holdout/cases.json")):
        spans = sentences(case["answer"])
        if len(spans) != len(case["expected"]):
            raise ValueError(f"Invalid holdout sentence labels: {case['id']}")
        gold2 = [{"id": f"{case['id']}.{i}", "claim": s.text, "expected": label}
                 for i, (s, label) in enumerate(zip(spans, case["expected"]), 1)]
        holdout_cases.append({"id": case["id"], "question": case["question"],
                              **evaluate_case(ref2, case["answer"], gold2)})
    heldout_rows = [row for case in holdout_cases for row in case["rows"]]
    original_holdout = {case["id"]: case["report"]["claims"]
                        for case in json.loads(read("holdout/phase1_0_output.json"))}
    baseline2 = []
    for case in holdout_cases:
        old = original_holdout[case["id"]]
        if [r["claim"] for r in case["rows"]] != [c["claim"] for c in old]:
            raise ValueError(f"Original holdout predictions misaligned: {case['id']}")
        baseline2.extend({**r, "actual": c["verdict"]} for r, c in zip(case["rows"], old))
    print_metrics("Phase 1.0 saved baseline", baseline)
    print_metrics("Phase 1.1 development", development["rows"])
    print_metrics("Phase 1.0 archived checker on second policy", baseline2)
    print_metrics("Phase 1.1 second-policy evaluation", heldout_rows)
    print("\nAll evidence, answer, alternate-evidence and line-number checks passed.")
    if args.write_output:
        for filename, data in [
            ("phase1_1_output.json", {"baseline_metrics": metrics(baseline),
                                     "metrics": metrics(development["rows"]), **development}),
            ("phase1_1_holdout_output.json", {"baseline_metrics": metrics(baseline2), "metrics": metrics(heldout_rows), "cases": holdout_cases}),
        ]:
            (HERE / filename).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
