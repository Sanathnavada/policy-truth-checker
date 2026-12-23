# Final validation and scope

The submission preserves the Phase 1.2 verifier. The final pass adds an optional, separate required-fact report, an off-topic example, a compact CLI summary and coverage tests. There are no new dependencies, models or infrastructure. The original API and JSON report are unchanged when coverage is not requested.

## Design rationale

| Reference reviewed | Decision |
|---|---|
| [RAGChecker evaluator source](https://github.com/amazon-science/RAGChecker/blob/main/ragchecker/evaluator.py) | Separate checking an answer's assertions from checking whether expected facts are present. Reuse the verifier in the reverse direction, with explicitly supplied required facts. |
| [Ragas factual correctness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/) | Treat completeness separately from correctness. Do not penalize an answer for every fact in a full policy: the checklist must contain only facts relevant to the question. |
| [DeepEval answer relevancy](https://deepeval.com/docs/metrics-answer-relevancy) | Question-relative relevance needs a question. Keep the reference-and-answer interface, demonstrate an off-topic unsupported addition, and avoid labeling all unsupported claims as off-topic. |

These projects informed the approach; none are required or imported. See [Phase 1.2 research and validation](PHASE_1_2_RESULTS.md) for the earlier grounding architecture and model comparison.

### Required-fact semantics

First verify each standalone checklist assertion against the policy. For a verified fact, reverse the comparison: treat the answer as the reference and look for evidence supporting the fact. Count it only if the evidence span belongs to an originally supported answer claim. This reduces the risk of crediting a fact stated inside an ungrounded assertion. The coverage report never changes the grounding verdict.

| Status | Meaning |
|---|---|
| `COVERED` | Grounded evidence in the answer supports the checklist fact. |
| `NOT_FOUND` | No supporting answer passage was found; the checker can miss a paraphrase. |
| `CONTRADICTED` | Explicit conflicting evidence in the answer. |
| `NEEDS_REVIEW` | Related or conflicting text prevents a reliable coverage decision. |
| `UNVERIFIED_REQUIRED_FACT` | The policy does not establish the supplied fact. Excluded from the coverage denominator. |

For the incomplete return example, the answer is `SUPPORTED`, but only one of three policy-verified required facts is covered. The item condition and support-contact requirements are flagged `NOT_FOUND`. Coverage is conservative; it may abstain on a changed numeric bound, because reverse entailment does not necessarily establish a contradiction. It is not automatic question answering or exhaustive omission detection.

## Verification

The earlier Phase 2 Lite package was tested from a fresh ZIP extraction. Python 3.12 in a clean virtual environment with only pip installed passed all nine applicable tests (two optional tests skipped). The verified CPU ONNX environment passed all 11 tests, with the same six demo outcomes in both modes. Model checksum verification and the legacy deterministic evaluation also passed. Tests exercise:

- Six original example cases, including contradiction, off-topic text and grounded-but-incomplete answers.
- Evidence span integrity, conditions, numeric mismatches, negation, compounds and conflicting policy passages.
- Separate grounding and coverage, invalid/unverified checklists, uncertainty and CLI JSON.
- Coverage against full hotel, equipment rental and library policies, including complete and incomplete answers.
- Semantic safety using a controlled test backend, and actual ONNX embeddings and NLI, including reverse verification of a paraphrased required fact.

The original six-policy benchmark uses frozen data (196 original labels across 39 answers). The fresh extraction reproduced all archived verdicts, evidence, reason codes and aggregate metrics for every split and passed all five acceptance gates. The evaluation checks dataset hashes, evidence traceability, archived deterministic reports, and five improvement/safety gates. Coverage adds no changes to claim extraction or verification. The coverage tests are functional checks, not a statistically representative completeness benchmark.

| Regression check | Result |
|---|---|
| Correct baseline labels regressed by semantic mode | 0 |
| New false supported or contradicted labels | 0 |
| Exact matches, rules / hybrid | 78 / 102 out of 196 |
| Reserved final set, rules / hybrid | 18 / 26 out of 64 |

The benchmark is assistant-labeled, not independently assessed; 73/196 sentences still require review in semantic mode. See the full original [summary](phase1_2/results_summary.json) and [technical report](PHASE_1_2_RESULTS.md), including remaining errors. Earlier historical baselines remain in the evaluation directory for reproducibility.

## Consolidated reviewer workflow

A final usability pass adds a standard-library Python launcher, a summary-first CLI, a seventh example demonstrating a real paraphrase, and batch JSON. There are no changes to the grounding core, semantic rules, original six example expectations or archived evaluation data.

| Fresh ZIP check (Python 3.12, Linux x86-64) | Result |
|---|---|
| `python run.py --verify`, clean environment without optional packages | 11 passed, 2 optional tests skipped; deterministic evaluation passed |
| First `python run.py --semantic --json` | Created a new virtual environment, installed pinned dependencies and verified the existing model cache; seven valid JSON reports |
| Second `python run.py --semantic --verify` | Reused environment and model cache; 13/13 tests passed |
| Full benchmark | 78/196 deterministic, 102/196 hybrid; all five gates passed |
| Invalid model cache path | Nonzero exit, clear error and fallback instruction on stderr; no malformed JSON |
| Paraphrase demo | Gift cards cannot be redeemed for cash: NEEDS_REVIEW → SUPPORTED with actual NLI |

The launcher calls the existing checksum-verified downloader; its cold download path was tested during Phase 1.2. This pass exercised the new environment creation and dependency installation against the already verified model cache, rather than downloading model weights again. Windows-compatible executable path selection is implemented but Windows itself was not available for testing. The semantic models require x86-64 with AVX2. The default path remains network-free and works without semantic dependencies.
