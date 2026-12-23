"""Compare offline deterministic and semantic modes on frozen sentence labels."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

from grounding_checker import check_answer
from grounding_checker.runtime import OnnxBackend
from grounding_checker.semantic import SemanticVerifier
from grounding_checker.text import sentences
from .evaluate import metrics, group_verdict, verify_traceability

HERE = Path(__file__).resolve().parent
NEW = HERE / "phase1_2"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_frozen() -> None:
    expected = read_json(NEW / "FROZEN_SHA256.json")
    for filename, digest in expected.items():
        if sha256((NEW / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen dataset has changed: {filename}")


def dataset(suite: str):
    """Yield document name, reference, case name, answer, manually assigned gold."""
    if suite == "development":
        yield ("handbook", (HERE / "policy.md").read_text(), "handbook",
               (HERE / "answer.txt").read_text(), read_json(HERE / "gold_labels.json"))
        ref = (HERE / "holdout/policy.md").read_text()
        for case in read_json(HERE / "holdout/cases.json"):
            spans = sentences(case["answer"])
            assert len(spans) == len(case["expected"])
            gold = [{"id": f"{case['id']}.{i}", "claim": s.text, "expected": label}
                    for i, (s, label) in enumerate(zip(spans, case["expected"]), 1)]
            yield "harbor_pine", ref, case["id"], case["answer"], gold
    else:
        for name in (("billing", "hotel") if suite == "validation" else ("library", "rental")):
            ref = (NEW / name / "policy.md").read_text()
            for case in read_json(NEW / name / "cases.json"):
                yield name, ref, case["id"], case["answer"], case["gold"]


def rows_for(reference: str, answer: str, gold: list[dict], report: dict) -> list[dict]:
    verify_traceability(reference, answer, report)
    grouped = defaultdict(list)
    for prediction in report["claims"]:
        grouped[prediction["sentence_index"]].append(prediction)
    if list(sorted(grouped)) != list(range(1, len(gold) + 1)):
        raise ValueError("Prediction and gold sentence counts do not align.")
    rows = []
    for i, g in enumerate(gold, 1):
        predictions = grouped[i]
        if any(p["source_sentence"] != g["claim"] for p in predictions):
            raise ValueError(f"Prediction and gold text mismatch for {g['id']}")
        rows.append({**g, "actual": group_verdict(predictions),
                     "reason_codes": [p["reason_code"] for p in predictions]})
    return rows


def compare_rows(old: list[dict], new: list[dict]) -> dict:
    assert [(r["id"],r["claim"],r["expected"]) for r in old] == [(r["id"],r["claim"],r["expected"]) for r in new]
    a, b = metrics(old), metrics(new)
    improved, regressed, false_contradictions, added_false_support = [], [], [], []
    for before, after in zip(old, new):
        gold, prev, curr = before["expected"], before["actual"], after["actual"]
        row = {"id": before["id"], "expected": gold, "baseline": prev, "hybrid": curr, "claim": before["claim"]}
        if prev != gold and curr == gold:
            improved.append(row)
        if prev == gold and curr != gold:
            regressed.append(row)
        if curr == "CONTRADICTED" and gold != "CONTRADICTED" and prev != "CONTRADICTED":
            false_contradictions.append(row)
        if curr == "SUPPORTED" and gold != "SUPPORTED" and prev != "SUPPORTED":
            added_false_support.append(row)
    return {"baseline": a, "hybrid": b, "improved": improved, "regressed": regressed,
            "new_false_support": added_false_support, "new_false_contradictions": false_contradictions}


def print_summary(name: str, summary: dict) -> None:
    a, b = summary["baseline"], summary["hybrid"]
    print(f"\n{name}: {a['total']} labeled sentences")
    for key in ("exact", "review", "support_precision", "support_recall", "contradiction_recall", "unsupported_recall", "mixed_recall", "false_support"):
        print(f"  {key:24} {a[key]} -> {b[key]}")
    print(f"  improved {len(summary['improved'])}; baseline-correct regressions {len(summary['regressed'])}; new false support {len(summary['new_false_support'])}; new false contradiction {len(summary['new_false_contradictions'])}")
    for key in ("regressed", "new_false_support", "new_false_contradictions"):
        for row in summary[key]:
            print(f"    {key}: {row['id']} {row['expected']} {row['baseline']} -> {row['hybrid']} | {row['claim']}")


def run_suite(suite: str, verifier: SemanticVerifier) -> dict:
    cases = []
    saved_legacy = {}
    if suite == "development":
        saved_legacy["handbook"] = read_json(HERE / "phase1_1_output.json")["report"]
        saved_legacy.update({case["id"]: case["report"] for case in read_json(HERE / "phase1_1_holdout_output.json")["cases"]})
    start = time.perf_counter()
    for document, reference, case, answer, gold in dataset(suite):
        t = time.perf_counter()
        old = check_answer(reference, answer)
        if suite == "development" and old != saved_legacy[case]:
            raise ValueError(f"Deterministic regression in {case}: report differs from Phase 1.1 archive.")
        elapsed_base = time.perf_counter() - t
        t = time.perf_counter()
        new = check_answer(reference, answer, semantic=verifier)
        elapsed_new = time.perf_counter() - t
        old_rows = rows_for(reference, answer, gold, old)
        new_rows = rows_for(reference, answer, gold, new)
        for old_claim, new_claim in zip(old["claims"], new["claims"]):
            assert old_claim["claim"] == new_claim["claim"]
            if old_claim["verdict"] in {"SUPPORTED", "CONTRADICTED"}:
                assert old_claim == {k: v for k, v in new_claim.items() if k != "semantic"}
        print(f"{suite}/{case}: {len(gold)} sentences, {elapsed_new:.2f}s", flush=True)
        cases.append({"document": document, "case": case, "baseline": old, "hybrid": new,
                      "baseline_rows": old_rows, "hybrid_rows": new_rows,
                      "baseline_seconds": elapsed_base, "hybrid_seconds": elapsed_new})
    def summarize(items):
        return compare_rows([r for c in items for r in c["baseline_rows"]],
                            [r for c in items for r in c["hybrid_rows"]])
    summary = summarize(cases)
    per_document = {doc: summarize([c for c in cases if c["document"] == doc])
                    for doc in dict.fromkeys(c["document"] for c in cases)}
    print_summary(suite, summary)
    for doc, values in per_document.items():
        print_summary(doc, values)
    return {"suite": suite, "summary": summary, "by_document": per_document, "cases": cases,
            "seconds": time.perf_counter() - start}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("development", "validation", "final", "all"), default="all")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--write-output", action="store_true")
    parser.add_argument("--assert-gates", action="store_true", help="Fail if the preregistered aggregate improvement/safety gates do not pass (all suites required).")
    args = parser.parse_args()
    if args.assert_gates and args.suite != "all":
        parser.error("--assert-gates requires --suite all")
    verify_frozen()
    t = time.perf_counter()
    backend = OnnxBackend(args.model_dir, threads=args.threads)
    print(f"Verified and loaded local models in {time.perf_counter()-t:.2f}s", flush=True)
    verifier = SemanticVerifier(backend)
    suites = ("development", "validation", "final") if args.suite == "all" else (args.suite,)
    reports = []
    for suite in suites:
        report = run_suite(suite, verifier)
        reports.append(report)
        if args.write_output:
            (NEW / f"results_{suite}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.suite == "all":
        cases = [case for report in reports for case in report["cases"]]
        aggregate = compare_rows([row for case in cases for row in case["baseline_rows"]],
                                 [row for case in cases for row in case["hybrid_rows"]])
        print_summary("ALL", aggregate)
        old, new = aggregate["baseline"], aggregate["hybrid"]
        gates = {
            "exact_improvement_at_least_10pp": (new["exact"] - old["exact"]) / old["total"] >= 0.10,
            "at_least_8_more_supported": new["support_recall"][0] - old["support_recall"][0] >= 8,
            "no_baseline_correct_regressions": not aggregate["regressed"],
            "no_new_false_support": not aggregate["new_false_support"],
            "no_new_false_contradictions": not aggregate["new_false_contradictions"],
        }
        print("Acceptance gates:", gates, flush=True)
        if args.write_output:
            (NEW / "results_summary.json").write_text(json.dumps({"aggregate": aggregate, "gates": gates,
                "suite_seconds": {r["suite"]: r["seconds"] for r in reports}}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.assert_gates and not all(gates.values()):
            raise SystemExit("Acceptance gate failed. Inspect the full reports.")


if __name__ == "__main__":
    main()
