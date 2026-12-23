"""Model-free cascade tests and an opt-in real ONNX integration test."""
import importlib.util
import os
from pathlib import Path
import unittest

from grounding_checker import check_answer, check_answer_with_coverage
from grounding_checker.runtime import NLIScores, OnnxBackend
from grounding_checker.semantic import SemanticVerifier

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class NeverBackend:
    def embed(self, texts):
        raise AssertionError("Protected deterministic result should not call inference.")

    def nli(self, pairs):
        raise AssertionError("Protected deterministic result should not call inference.")


class ConstantBackend:
    """Adversarial controlled model; never used to measure real accuracy."""

    def __init__(self, score):
        self.score = score
        self.calls = []

    def embed(self, texts):
        import numpy as np
        return np.ones((len(texts), 1), dtype=np.float32)

    def nli(self, pairs):
        self.calls.extend(pairs)
        return [self.score] * len(pairs)


class SemanticTests(unittest.TestCase):
    def test_protected_verdicts_do_not_invoke_model(self):
        verifier = SemanticVerifier(NeverBackend())
        cases = [
            ("Returns are accepted within 30 days.", "Returns are accepted within 30 days.", "SUPPORTED"),
            ("Returns are accepted within 30 days.", "Returns are accepted within 60 days.", "CONTRADICTED"),
            ("Returns are accepted within 30 days.", "Returns are accepted within 10 days.", "NEEDS_REVIEW"),
            ("The following return policy applies only to unused items. Returns are accepted within 30 days.", "Returns are accepted within 30 days.", "NEEDS_REVIEW"),
            ("Refunds take 5 days. Refunds take 10 days.", "Refunds take 5 days.", "NEEDS_REVIEW"),
        ]
        for reference, answer, verdict in cases:
            with self.subTest(answer=answer, reference=reference):
                base = check_answer(reference, answer)
                hybrid = check_answer(reference, answer, semantic=verifier)
                actual = hybrid["claims"][0]
                self.assertEqual(actual["verdict"], verdict)
                self.assertEqual({k: v for k, v in actual.items() if k != "semantic"}, base["claims"][0])
                self.assertEqual(actual["semantic"]["status"], "PRESERVED")

    @unittest.skipUnless(HAS_NUMPY, "Install optional NumPy dependency for hybrid unit tests.")
    def test_bidirectional_gate_and_numeric_scope_safety(self):
        backend = ConstantBackend(NLIScores(.99, .005, .005))
        verifier = SemanticVerifier(backend)
        ref = "The manager must approve bookings."
        answer = "A supervisor is required to authorize reservations."
        item = check_answer(ref, answer, semantic=verifier)["claims"][0]
        self.assertEqual(item["reason_code"], "SEMANTIC_ENTAILMENT")
        self.assertIn((ref, answer), backend.calls)
        self.assertIn((answer, ref), backend.calls)
        self.assertEqual(item["evidence"], ref[item["evidence_start"]:item["evidence_end"]])
        # A compound that the old splitter cannot decompose must never
        # receive a blanket support verdict from a confident NLI model.
        compound = check_answer(
            "An upgrade takes effect immediately. A downgrade is scheduled for the next renewal date.",
            "An upgrade becomes active at once, and a downgrade takes effect immediately too.",
            semantic=SemanticVerifier(NeverBackend()),
        )
        self.assertEqual(compound["claims"][0]["semantic"]["status"], "UNSPLIT_COMPOUND")
        self.assertNotEqual(compound["claims"][0]["verdict"], "SUPPORTED")
        for r, a in [
            ("The rental period lasts 30 days.", "Guests have the equipment for 60 days."),
            ("Only authorized personnel can view records.", "Staff can see the records."),
        ]:
            with self.subTest(answer=a):
                item = check_answer(r, a, semantic=verifier)["claims"][0]
                self.assertNotEqual(item["verdict"], "SUPPORTED")

    @unittest.skipUnless(os.environ.get("RUN_SEMANTIC_TESTS") == "1", "Set RUN_SEMANTIC_TESTS=1 to run real model tests.")
    def test_actual_onnx_inference(self):
        backend = OnnxBackend(Path(os.environ["GROUNDING_MODEL_DIR"]) if "GROUNDING_MODEL_DIR" in os.environ else None)
        scores = backend.nli([("The dog is running.", "An animal is moving."),
                              ("No animals are allowed inside.", "Animals are allowed inside.")])
        self.assertGreater(scores[0].entailment, .9)
        self.assertGreater(scores[1].contradiction, .9)
        self.assertIsNone(backend.nli([("word " * 600, "A statement.")])[0])
        embeddings = backend.embed(["Refunds are paid to the original card.", "Refunds go back to the payment card.", "The sky is blue."])
        self.assertEqual(embeddings.shape, (3, 384))
        self.assertGreater(embeddings[0] @ embeddings[1], embeddings[0] @ embeddings[2])
        self.assertEqual(os.environ["ORT_DISABLE_TELEMETRY"], "1")
        checker = SemanticVerifier(backend)
        report = check_answer("Employees must obtain manager approval before booking business travel.",
                              "A manager must approve business travel before an employee books it.", semantic=checker)
        self.assertEqual(report["claims"][0]["reason_code"], "SEMANTIC_ENTAILMENT")
        facts = ["Employees must obtain manager approval before booking business travel.",
                 "Employees must retain receipts for travel expenses."]
        coverage = check_answer_with_coverage(
            " ".join(facts), "A manager must approve business travel before an employee books it.",
            facts, semantic=checker,
        )
        self.assertEqual(coverage["verdict"], "SUPPORTED")
        self.assertEqual(coverage["coverage"]["counts"], {"COVERED": 1, "NOT_FOUND": 1})
        self.assertEqual(coverage["coverage"]["facts"][0]["answer_check"]["reason_code"], "SEMANTIC_ENTAILMENT")
        import json
        root = Path(__file__).resolve().parent.parent
        reference = (root / "examples/support_policy.md").read_text(encoding="utf-8")
        cases = json.loads((root / "examples/cases.json").read_text(encoding="utf-8"))
        for case in cases:
            if "expected_semantic_claims" in case:
                paraphrase = check_answer(reference, case["answer"], semantic=checker)
                self.assertEqual([c["verdict"] for c in paraphrase["claims"]], case["expected_semantic_claims"])



if __name__ == "__main__":
    unittest.main()
