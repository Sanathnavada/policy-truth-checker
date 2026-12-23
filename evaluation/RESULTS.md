# End-to-end evaluation of the Phase 1 checker

## Setup

The reference is an original fictional Northstar Labs employee handbook, inspired by the structure of public employee handbooks. It has 13 sections and approximately 1,124 words covering work arrangements, leave, equipment, expenses, security, learning, conduct and offboarding. Its invented benefits are not statements about any real company or legal entitlements.

The answer contains 45 candidate claims, one per line. It is a deliberately adversarial evaluation answer combining policy topics, not a natural answer to one employee's question. The dataset was written and labeled for this evaluation, independently of the checker output but by the same assistant that wrote the checker. The labels have not been independently reviewed. The test is illustrative and not a representative benchmark.

The gold file identifies supported, contradicted, unsupported and mixed claims. A mixed claim contains both a supported and an unsupported or incorrect component. The checker has no separate contradiction or mixed labels: those comparisons reveal what it can and cannot identify.

## Run the exact evaluation

From the project root, with Python 3.10 or newer:

```bash
python3 -m grounding_checker --reference evaluation/policy.md --answer evaluation/answer.txt --json > evaluation/checker_output.json
python3 -m evaluation.evaluate
python3 -m unittest discover -s tests -v
```

The evaluation script verifies that the checker split the answer into exactly the expected 45 claims before comparing verdicts. `checker_output.json` contains the original run's full output, including evidence and reasons. The script runs the checker again; it does not silently read a saved prediction file.

## Observed results

| Manually assigned label | Checker: supported | Checker: needs review | Checker: unsupported | Total |
|---|---:|---:|---:|---:|
| Supported | 8 | 10 | 0 | 18 |
| Contradicted | 0 | 14 | 0 | 14 |
| Unsupported | 1 | 7 | 2 | 10 |
| Mixed | 0 | 3 | 0 | 3 |
| **Total** | **9** | **34** | **2** | **45** |

The checker marks only 8 of 18 supported claims as supported. Those eight are exact source sentences. All eight supported paraphrases and both supported multi-sentence deductions require review. The checker marks 2 unsupported claims as unsupported and 7 as needing review. It gives 1 unsupported claim an incorrect supported verdict. All 14 contradictions and all 3 mixed claims require review; it does not classify their actual errors.

Among its 9 supported verdicts, 8 are correct and 1 is incorrect (8/9, about 89% precision on this tiny constructed sample). It identifies 8/18 supported claims (about 44% recall). These figures treat MIXED as not fully supported and NEEDS_REVIEW as an abstention, not a wrong classification. They do not measure general model accuracy and should not be extrapolated to other documents. The sample deliberately includes exact matches and difficult constructed cases, so its composition drives the results.

## Most important failure: a condition in the preceding sentence

The policy states that the three-day remote allowance applies only to approved hybrid roles. Its next sentence says: “Employees can work remotely up to three days per week.”

The answer repeats that second sentence without the eligibility restriction. The checker reports **SUPPORTED** because the sentence exactly matches, but the standalone claim overgeneralizes the policy. This is a false positive with a potentially material impact. Literal matching does not prove that a statement is supported in context.

Other clear failures: it does not recognize correct paraphrases, cannot distinguish wrong values from supported paraphrases, does not extract the supported and incorrect parts of a compound sentence, and often calls unrelated claims NEEDS_REVIEW because they share generic vocabulary with the handbook.

## Boundaries of this evaluation

- One fictional document, one combined answer, 45 manually authored claims, and a single labeler. There is no held-out sample or independent annotation review.
- Sentence boundaries are deliberately one claim candidate per line. Real generated answers may use prose, compound claims and pronouns that this test does not fully represent.
- The invented handbook is only a test reference, not a source of real employee rights or legal advice.
- The checker and the evaluation can both be wrong. The gold labels include explanations in `gold_labels.json` for inspection.
- Missing required facts and off-topic detection are not evaluated here because Phase 1 does not implement them, and no specific user question or list of required facts is supplied.

## References consulted for realistic section ideas

- 37signals public employee handbook: https://github.com/basecamp/handbook
- GitLab public time-off handbook: https://handbook.gitlab.com/handbook/people-group/time-off-and-absence/time-off-types/
- Wednesday Solutions public leave policy: https://github.com/wednesday-solutions/Wednesday-Playbook/blob/master/employee-handbook/how-we-work/leave-policy.md

The fictional policy does not copy those companies' benefit amounts or claim to represent their policies.
