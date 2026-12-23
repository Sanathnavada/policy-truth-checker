import json
from pathlib import Path
import unittest

from grounding_checker import check_answer, check_answer_with_coverage


ROOT = Path(__file__).resolve().parent.parent


class GroundingTests(unittest.TestCase):
    def test_example_cases(self):
        reference = (ROOT / "examples/support_policy.md").read_text(encoding="utf-8")
        cases = json.loads((ROOT / "examples/cases.json").read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(case=case["name"]):
                if "required_facts" in case:
                    result = check_answer_with_coverage(reference, case["answer"], case["required_facts"])
                    self.assertEqual([f["status"] for f in result["coverage"]["facts"]], case["expected_coverage"])
                else:
                    result = check_answer(reference, case["answer"])
                self.assertEqual(result["verdict"], case["expected_overall"])
                self.assertEqual([item["verdict"] for item in result["claims"]], case["expected_claims"])
                for item in result["claims"]:
                    if item["evidence"]:
                        self.assertIn(item["evidence"], reference)

    def test_conservative_matching_and_input_validation(self):
        reference = "# Returns\nCustomers may request a return within 30 days of delivery.\n"
        for claim in ["Customers may request a return within 60 days of delivery.",
                      "Customers may not request a return within 30 days of delivery.",
                      "Customers may request a return within 30 days of delivery, with no exceptions."]:
            with self.subTest(claim=claim):
                result = check_answer(reference, claim)
                self.assertNotEqual(result["claims"][0]["verdict"], "SUPPORTED")
                self.assertEqual(result["claims"][0]["section"], "Returns")
        self.assertEqual(check_answer(reference, "customers may request a return within 30 days of delivery!")["verdict"], "SUPPORTED")
        with self.assertRaises(ValueError):
            check_answer("", "A claim.")
        with self.assertRaises(ValueError):
            check_answer(reference, "   ")


    def test_aligned_rules_and_abstention(self):
        pairs = [
            ("The allowance is ₹12,000.", "The allowance is ₹24,000.", "CONTRADICTED", "NUMERIC_CONFLICT"),
            ("The allowance is ₹12,000.", "The allowance is INR 12000.", "SUPPORTED", "NORMALIZED_MATCH"),
            ("The allowance is ₹12,000.", "The allowance is USD 12000.", "NEEDS_REVIEW", "UNIT_CONFLICT"),
            ("Customers should report lost items within 24 hours.", "Customers should report lost items within one day.", "SUPPORTED", "NORMALIZED_MATCH"),
            ("Refunds are processed within 7 business days.", "Refunds are processed within seven calendar days.", "NEEDS_REVIEW", "UNIT_CONFLICT"),
            ("Returns are accepted within 30 days.", "Returns are accepted within 15 days.", "NEEDS_REVIEW", "NARROWER_LIMIT"),
            ("The plan does not include 5 days of leave.", "The plan does not include 10 days of leave.", "NEEDS_REVIEW", "NEGATED_QUANTITY"),
            ("Returns are accepted within 30 days.", "Returns are accepted within 45 days.", "CONTRADICTED", "NUMERIC_CONFLICT"),
            ("Support does not ask customers for passwords.", "Support does ask customers for passwords.", "CONTRADICTED", "NEGATION_CONFLICT"),
            ("Managers conduct a review twice per year.", "Managers conduct a review once per year.", "CONTRADICTED", "NUMERIC_CONFLICT"),
            ("Customers may request a refund.", "Customers must request a refund.", "NEEDS_REVIEW", "MODALITY_CHANGED"),
            ("The manager approves the employee.", "The employee approves the manager.", "NEEDS_REVIEW", "RELATED_UNRESOLVED"),
            ("Refunds take 5 days. Refunds take 10 days.", "Refunds take 5 days.", "NEEDS_REVIEW", "SOURCE_CONFLICT"),
            ("Customers may use promotional vouchers on eligible orders.", "Customers may use promotional vouchers on all orders.", "NEEDS_REVIEW", "QUALIFIER_CHANGED"),
        ]
        for reference, answer, verdict, code in pairs:
            with self.subTest(answer=answer):
                result = check_answer(reference, answer)["claims"][0]
                self.assertEqual((result["verdict"], result["reason_code"]), (verdict, code))

    def test_context_compounds_and_traceability(self):
        reference = (
            "# Remote work\n"
            "The following allowance applies only to approved employees.\n"
            "Employees can work remotely up to three days per week.\n\n"
            "# Refunds\n"
            "Refunds are issued to the original\npayment method. "
            "Gift cards cannot be redeemed for cash.\n"
        )
        missing = check_answer(reference, "Employees can work remotely up to three days per week.")
        self.assertEqual(missing["claims"][0]["reason_code"], "CONTEXT_QUALIFIER")
        self.assertIn("only to approved employees", missing["claims"][0]["evidence"])
        supplied = check_answer(reference, "The following allowance applies only to approved employees. Employees can work remotely up to three days per week.")
        self.assertEqual(supplied["verdict"], "SUPPORTED")
        answer = "- Refunds are issued to the original payment method, and gift cards can be redeemed for cash."
        report = check_answer(reference, answer)
        self.assertEqual(report["verdict"], "PARTIALLY_SUPPORTED")
        self.assertEqual([c["verdict"] for c in report["claims"]], ["SUPPORTED", "CONTRADICTED"])
        for c in report["claims"]:
            self.assertEqual(c["claim"], answer[c["answer_start"]:c["answer_end"]])
            self.assertEqual(c["source_sentence"], answer[c["sentence_start"]:c["sentence_end"]])
            self.assertEqual(c["evidence"], reference[c["evidence_start"]:c["evidence_end"]])
            self.assertEqual(c["section"], "Refunds")
        self.assertNotEqual(report["claims"][0]["answer_end"], report["claims"][1]["answer_end"])
        condition = "If the item is damaged, returns are free and customers may request a replacement."
        self.assertEqual(len(check_answer(reference, condition)["claims"]), 1)

    def test_overall_verdict_reports_contradiction(self):
        reference = (ROOT / "examples/support_policy.md").read_text(encoding="utf-8")
        contradicted = "Customers may request a return within 60 days of delivery."
        unsupported = "Every purchase includes a free annual cinema subscription."
        supported = "Customers may request a return within 30 days of delivery."
        cases = [
            (contradicted, "CONTRADICTED"),
            (contradicted + " " + unsupported, "CONTRADICTED"),
            (unsupported, "UNSUPPORTED"),
            (supported + " " + contradicted, "PARTIALLY_SUPPORTED"),
        ]
        for answer, overall in cases:
            with self.subTest(answer=answer):
                self.assertEqual(check_answer(reference, answer)["verdict"], overall)

if __name__ == "__main__":
    unittest.main()
