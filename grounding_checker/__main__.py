"""Run the included examples or check a user's own text files."""

import argparse
import json
import os
from pathlib import Path
import sys

from .checker import check_answer
from .coverage import check_answer_with_coverage
from .runtime import OnnxBackend
from .semantic import SemanticVerifier

ROOT = Path(__file__).resolve().parent.parent


def verdict_label(label: str) -> str:
    """Color only interactive Unix terminals; plain labels stay readable everywhere."""
    colors = {"SUPPORTED": "32", "COVERED": "32", "CONTRADICTED": "31",
              "UNSUPPORTED": "31", "NOT_FOUND": "33", "NEEDS_REVIEW": "33",
              "PARTIALLY_SUPPORTED": "33", "UNVERIFIED_REQUIRED_FACT": "33"}
    if sys.stdout.isatty() and os.name != "nt" and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb":
        return f"\033[{colors.get(label, '0')}m{label}\033[0m"
    return label


def print_report(report: dict) -> None:
    print(f"Overall: {verdict_label(report['verdict'])}")
    if report.get("mode"):
        print(f"Mode: {report['mode']}")
    labels = ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "NEEDS_REVIEW")
    print(f"Claims: {len(report['claims'])} total | " + " | ".join(
        f"{report['counts'].get(label, 0)} {label.lower().replace('_', ' ')}" for label in labels))
    if "coverage" in report:
        coverage = report["coverage"]
        verified = coverage["policy_verified"]
        print(f"Required facts: {coverage['counts'].get('COVERED', 0)}/{verified} policy-verified facts covered"
              if verified else "Required facts: none could be verified against the policy")
        print("Coverage: " + " | ".join(f"{n} {label.lower().replace('_', ' ')}"
                                      for label, n in coverage["counts"].items()))
    for i, item in enumerate(report["claims"], 1):
        print(f"\n{i}. {verdict_label(item['verdict'])}: {item['claim']}")
        if item["evidence"]:
            label = {"SUPPORTED": "Supporting evidence", "CONTRADICTED": "Conflicting evidence"}.get(item["verdict"], "Related passage (not proof)")
            section = f" [{item['section']}]" if item["section"] else ""
            print(f"   {label}{section} (lines {item['line_start']}–{item['line_end']}): {item['evidence']}")
        for alternative in item["alternatives"]:
            print(f"   Alternative [{alternative['verdict']}, lines {alternative['line_start']}–{alternative['line_end']}]: {alternative['text']}")
        print(f"   {item['reason_code']}: {item['reason']}")
    if "coverage" in report:
        print("\nRequired-fact details:")
        for fact in report["coverage"]["facts"]:
            print(f"  {verdict_label(fact['status'])}: {fact['fact']}")
            print(f"    {fact['reason']}")
            found = fact["answer_check"]
            if found and found["evidence"]:
                print(f"    Answer passage (lines {found['line_start']}–{found['line_end']}): {found['evidence']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check answer sentences against a reference policy. Deterministic by default; optional local semantic models.")
    parser.add_argument("--reference", type=Path, help="Path to a UTF-8 reference text or Markdown file")
    parser.add_argument("--answer", type=Path, help="Path to a UTF-8 answer text file")
    parser.add_argument("--required-facts", type=Path, help="Optional UTF-8 file with one required assertion per nonempty line")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable JSON report")
    parser.add_argument("--semantic", action="store_true", help="Enable local hybrid retrieval and NLI (optional models).")
    parser.add_argument("--model-dir", type=Path, help="Directory containing verified ONNX model artifacts.")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.model_dir is not None and not args.semantic:
        parser.error("--model-dir requires --semantic")
    if args.required_facts is not None and not args.reference:
        parser.error("--required-facts requires --reference and --answer")
    if bool(args.reference) != bool(args.answer):
        parser.error("--reference and --answer must be supplied together")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    try:
        semantic = SemanticVerifier(OnnxBackend(args.model_dir)) if args.semantic else None
        if args.reference:
            reference = args.reference.read_text(encoding="utf-8")
            answer = args.answer.read_text(encoding="utf-8")
            if args.required_facts is not None:
                facts = [line.strip() for line in args.required_facts.read_text(encoding="utf-8").splitlines() if line.strip()]
                report = check_answer_with_coverage(reference, answer, facts, semantic=semantic)
            else:
                report = check_answer(reference, answer, semantic=semantic)
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                print_report(report)
        else:
            reference = (ROOT / "examples" / "support_policy.md").read_text(encoding="utf-8")
            cases = json.loads((ROOT / "examples" / "cases.json").read_text(encoding="utf-8"))
            results = []
            for case in cases:
                if "required_facts" in case:
                    report = check_answer_with_coverage(reference, case["answer"], case["required_facts"], semantic=semantic)
                else:
                    report = check_answer(reference, case["answer"], semantic=semantic)
                result = {key: case[key] for key in ("name", "question", "answer") if key in case}
                result["report"] = report
                if "expected_semantic_claims" in case:
                    baseline = check_answer(reference, case["answer"]) if semantic else report
                    result["rules_only_verdict"] = baseline["verdict"]
                results.append(result)
            if args.json:
                print(json.dumps({"mode": "hybrid" if semantic else "deterministic", "cases": results},
                                 indent=2, ensure_ascii=False))
            else:
                print("GROUNDED OR NOT | " + ("Layer 1 + 2 (semantic)" if semantic else "Layer 1 (deterministic)"))
                print("=" * 70)
                for i, result in enumerate(results, 1):
                    report = result["report"]
                    covered = report.get("coverage")
                    summary = f"{report['counts'].get('SUPPORTED', 0)}/{len(report['claims'])} claims supported"
                    for label in ("CONTRADICTED", "UNSUPPORTED", "NEEDS_REVIEW"):
                        if report["counts"].get(label):
                            summary += f"; {report['counts'][label]} {label.lower().replace('_', ' ')}"
                    if covered:
                        summary += f"; {covered['counts'].get('COVERED', 0)}/{covered['policy_verified']} required facts covered"
                    print(f"{i}. {result['name']}\n   {verdict_label(report['verdict'])} | {summary}")
                    if "rules_only_verdict" in result:
                        print(f"   Layer 1: {result['rules_only_verdict']} -> Layer 1 + 2: {report['verdict']}")
                print("\nCLAIM DETAILS")
                for i, result in enumerate(results, 1):
                    print(f"\n{'=' * 70}\n{i}. {result['name']}\n{'=' * 70}")
                    if "question" in result:
                        print(f"Question: {result['question']}")
                    print_report(result["report"])
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
