"""Reviewer workflow: no models or network needed for these tests."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from grounding_checker import check_answer

ROOT = Path(__file__).resolve().parent.parent


class LauncherTests(unittest.TestCase):
    def launch(self, *args, cwd=ROOT):
        return subprocess.run(
            [sys.executable, str(ROOT / "run.py"), *map(str, args)],
            cwd=cwd, capture_output=True, encoding="utf-8",
        )

    def test_batch_json_and_summary(self):
        completed = self.launch("--json")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["mode"], "deterministic")
        examples = json.loads((ROOT / "examples/cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(report["cases"]), len(examples))
        for case, example in zip(report["cases"], examples):
            self.assertEqual(case["report"]["verdict"], example["expected_overall"])
        self.assertEqual(report["cases"][-1]["rules_only_verdict"], "NEEDS_REVIEW")
        human = self.launch()
        self.assertEqual(human.returncode, 0)
        self.assertLess(human.stdout.index("Paraphrase"), human.stdout.index("CLAIM DETAILS"))
        self.assertIn("Supporting evidence", human.stdout)
        self.assertNotIn("\x1b", human.stdout)

    def test_custom_files_and_failure_before_setup(self):
        with tempfile.TemporaryDirectory(prefix="grounding checker ") as folder:
            directory = Path(folder)
            reference = "Gift cards cannot be exchanged for cash."
            (directory / "policy.md").write_text(reference, encoding="utf-8")
            (directory / "answer.txt").write_text(reference, encoding="utf-8")
            result = self.launch("--reference", "policy.md", "--answer", "answer.txt", "--json", cwd=directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), check_answer(reference, reference))
        invalid = self.launch("--semantic", "--reference", "missing.md")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertNotIn("Setup:", invalid.stderr)
        invalid = self.launch("--verify", "--json")
        self.assertNotEqual(invalid.returncode, 0)


if __name__ == "__main__":
    unittest.main()
