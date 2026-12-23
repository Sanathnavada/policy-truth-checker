import json
from pathlib import Path
import subprocess
import sys
import unittest

from grounding_checker import check_answer, check_answer_with_coverage

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = (
    "Customers may request a return within 30 days of delivery.\n"
    "Returned items must be unused.\n"
    "Customers must contact support before sending an item back.\n"
)
FACTS = [
    "Customers may request a return within 30 days of delivery.",
    "Returned items must be unused.",
    "Customers must contact support before sending an item back.",
]


class CoverageTests(unittest.TestCase):
    def test_separate_grounding_and_coverage(self):
        answer = FACTS[0]
        base = check_answer(REFERENCE, answer)
        report = check_answer_with_coverage(REFERENCE, answer, FACTS)
        self.assertEqual({k: v for k, v in report.items() if k != "coverage"}, base)
        self.assertEqual(report["verdict"], "SUPPORTED")
        self.assertEqual(report["coverage"]["counts"], {"COVERED": 1, "NOT_FOUND": 2})
        self.assertEqual(report["coverage"]["policy_verified"], 3)
        accepted = check_answer_with_coverage(REFERENCE, REFERENCE, FACTS)
        self.assertEqual(accepted["coverage"]["counts"], {"COVERED": 3})
        for item in accepted["coverage"]["facts"]:
            for text, key in [(REFERENCE, "policy_check"), (REFERENCE, "answer_check")]:
                evidence = item[key]
                self.assertEqual(evidence["evidence"], text[evidence["evidence_start"]:evidence["evidence_end"]])

    def test_conflicts_unverified_requirements_and_uncertainty(self):
        wrong = "Customers may not request a return within 30 days of delivery."
        report = check_answer_with_coverage(REFERENCE, wrong, [FACTS[0], "A free movie ticket is included."])
        self.assertEqual(report["coverage"]["counts"], {"CONTRADICTED": 1, "UNVERIFIED_REQUIRED_FACT": 1})
        self.assertEqual(report["coverage"]["policy_verified"], 1)
        self.assertIsNone(report["coverage"]["facts"][1]["answer_check"])
        # Reversing a widened limit is not automatically a contradiction:
        # the original rules deliberately abstain on narrower bounds.
        wider = check_answer_with_coverage(REFERENCE,
            "Customers may request a return within 60 days of delivery.", [FACTS[0]])
        self.assertEqual(wider["verdict"], "CONTRADICTED")
        self.assertEqual(wider["coverage"]["counts"], {"NEEDS_REVIEW": 1})
        conflicting = check_answer_with_coverage(REFERENCE, FACTS[0] + " " + wrong, [FACTS[0]])
        self.assertEqual(conflicting["coverage"]["counts"], {"NEEDS_REVIEW": 1})
        # A related, unresolved statement must not be counted as covered.
        ambiguous = check_answer_with_coverage(REFERENCE, "Customers may request a return within 30 days of delivery, with no exceptions.", [FACTS[0]])
        self.assertEqual(ambiguous["coverage"]["counts"], {"NEEDS_REVIEW": 1})
        for invalid in ([], [""], ["May I return this?"], ["First claim. Second claim."], FACTS + [FACTS[0]], "# Heading"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    check_answer_with_coverage(REFERENCE, FACTS[0], invalid)

    def test_coverage_in_full_policy_documents(self):
        # Question-specific checklists on complete policies, not isolated sentences.
        cases = [
            ("hotel", ["Rooms are available from 15:00 on the arrival date.",
                       "Early check-in depends on availability and cannot be guaranteed.",
                       "Standard checkout is by 11:00."], [0, 1], "SUPPORTED",
             {"COVERED": 2, "NOT_FOUND": 1}),
            ("rental", ["A deposit is not a payment toward the rental fee.",
                        "Card deposits may take 6 business days to appear after release.",
                        "A renter who pays a deposit must also pay the full rental charge before collection."],
             [0, 1, 2], "SUPPORTED", {"COVERED": 3}),
            ("library", ["Juniper does not levy daily overdue fines on ordinary books.",
                         "Borrowing privileges are suspended when an ordinary book is more than 14 calendar days overdue."],
             [0], "SUPPORTED", {"COVERED": 1, "NOT_FOUND": 1}),
        ]
        for policy, facts, included, expected_grounding, expected_coverage in cases:
            with self.subTest(policy=policy):
                reference = (ROOT / "evaluation" / "phase1_2" / policy / "policy.md").read_text(encoding="utf-8")
                answer = "\n".join(facts[i] for i in included)
                result = check_answer_with_coverage(reference, answer, facts)
                self.assertEqual(result["verdict"], expected_grounding)
                self.assertEqual(result["coverage"]["counts"], expected_coverage)

    def test_cli_json_coverage(self):
        result = subprocess.run(
            [sys.executable, "-m", "grounding_checker", "--reference", "examples/support_policy.md",
             "--answer", "examples/incomplete_answer.txt", "--required-facts", "examples/required_facts.txt", "--json"],
            cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8",
        )
        report = json.loads(result.stdout)
        self.assertEqual(report["verdict"], "SUPPORTED")
        self.assertEqual(report["coverage"]["counts"], {"COVERED": 1, "NOT_FOUND": 2})


if __name__ == "__main__":
    unittest.main()
