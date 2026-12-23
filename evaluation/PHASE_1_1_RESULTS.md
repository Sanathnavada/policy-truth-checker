# Phase 1.1 — validation report

## Scope and research

Phase 1.0 recognized complete literal sentences and otherwise used lexical matching to find related passages. The initial 45-claim evaluation revealed missed contradictions, missed paraphrases, weak retrieval and a false-supported verdict that omitted a neighboring eligibility requirement.

The revised implementation is original, dependency-free Python. Its design was informed by:

- [RAGChecker repository and tutorial](https://github.com/amazon-science/RAGChecker/blob/main/tutorial/ragchecker_tutorial_en.md): separates claim extraction from claim verification; its approach uses LLMs, while ours uses conservative segmentation and rules. This motivates the separation of stages rather than copying its implementation.
- [SummaC (TACL, 2022)](https://aclanthology.org/2022.tacl-1.10/): investigates sentence-granularity inconsistency detection. We use short sentence windows for retrieval while keeping precise individual evidence spans.
- [EQUATE (CoNLL, 2019)](https://aclanthology.org/K19-1033/): distinguishes numerical and verbal reasoning; motivates explicitly typed quantities and alignment rather than assuming similarity solves numerical conflicts.
- [Groundrails API documentation](https://github.com/stellarshenson/groundrails/blob/main/docs/api-reference.md): a public project with evidence-linked verdicts and explicit numeric-conflict reporting. We adopted the design idea, not its code or dependency stack.
- [Python difflib documentation](https://docs.python.org/3.12/library/difflib.html): `SequenceMatcher` is used for detecting changed qualifier tokens only, never as a support classifier.

No LLM, embedding model, NLI model, vector database or paid service is used. The goal was a compact architecture that can later accommodate a semantic verifier without changing the CLI or report contract.

## Evaluation method

- **Development:** original fictional Northstar Labs handbook (13 sections, about 1,124 words), unchanged 45 sentence-level gold labels. The Phase 1.0 results are the previously saved `checker_output.json`. The original `gold_labels.json` and baseline output were preserved byte-for-byte.
- **Second policy:** independently separated fictional Harbor & Pine customer-service policy (about 354 words, six sections), with six natural question/answer fixtures and 23 manually specified sentence labels. This fixture was created before the revised checker was implemented and was first scored after its rule-level tests passed. Same assistant wrote the fixtures and implementation; this is not independent annotation or a blind external benchmark.
- For comparability, group extracted clauses by original sentence. A sentence is MIXED if it contains both a supported and a confirmed unsupported/contradicted claim. NEEDS_REVIEW is an abstention; it does not match any of the four gold labels. Other groups retain their respective verdicts.
- The original Phase 1.0 checker was also extracted from the prior project archive and run against the second policy (saved as `holdout/phase1_0_output.json`). Both baseline files contain actual previous predictions, not simulated estimates.
- The evaluation validates source/answer text offsets, evidence line numbers, alternative evidence substrings, original sentence membership and alignment with the labels.

## Observed results

| Measure | Handbook 1.0 | Handbook 1.1 | Second policy 1.0 | Second policy 1.1 |
|---|---:|---:|---:|---:|
| Exact gold-label matches | 10/45 (22%) | **24/45 (53%)** | 11/23 (48%) | **20/23 (87%)** |
| Needs review | 34/45 | **21/45** | 11/23 | **3/23** |
| Supported precision | 8/9 | **8/8** | 8/9 | **11/11** |
| Supported recall | 8/18 | 8/18 | 8/11 | **11/11** |
| Contradiction recall | 0/14 | **9/14** | 0/6 | **5/6** |
| Unsupported recall | 2/10 | **5/10** | 3/5 | 3/5 |
| Mixed detection | 0/3 | **2/3** | 0/1 | **1/1** |
| Incorrect supported verdicts | 1 | **0** | 1 | **0** |

Precision is the fraction of definitive SUPPORTED predictions that have a fully supported gold label. Recall is the fraction of that gold category that the checker correctly resolves. These are descriptive counts on small constructed datasets (68 originally labeled sentences in total, 47 + 25 extracted candidate claims); they are not estimates of accuracy on real-world policies. Abstentions are counted separately, not silently omitted from the exact-match denominator.

### Development confusion matrix (Phase 1.1)

| Gold label | Supported | Contradicted | Unsupported | Mixed | Needs review |
|---|---:|---:|---:|---:|---:|
| Supported | 8 | 0 | 0 | 0 | 10 |
| Contradicted | 0 | 9 | 0 | 0 | 5 |
| Unsupported | 0 | 0 | 5 | 0 | 5 |
| Mixed | 0 | 0 | 0 | 2 | 1 |

### Second-policy confusion matrix (Phase 1.1)

| Gold label | Supported | Contradicted | Unsupported | Mixed | Needs review |
|---|---:|---:|---:|---:|---:|
| Supported | 11 | 0 | 0 | 0 | 0 |
| Contradicted | 0 | 5 | 0 | 0 | 1 |
| Unsupported | 0 | 0 | 3 | 0 | 2 |
| Mixed | 0 | 0 | 0 | 1 | 0 |

### Concrete fixes

| Example | Phase 1.0 | Phase 1.1 |
|---|---|---|
| Home-office allowance ₹24,000 instead of ₹12,000 | NEEDS_REVIEW | CONTRADICTED — numeric conflict |
| Performance review four times instead of twice each year | NEEDS_REVIEW | CONTRADICTED — frequency conflict |
| Business travel does not need the explicitly required approval | NEEDS_REVIEW | CONTRADICTED — approval conflict |
| Employee can work remotely up to three days without copying nearby eligibility restriction | SUPPORTED (false) | NEEDS_REVIEW — context qualifier |
| Returns within 21 days without copying adjacent unused/tagged-item eligibility | SUPPORTED (false) | NEEDS_REVIEW — context qualifier |
| Missing parcel within two days vs reference 48 hours | NEEDS_REVIEW | SUPPORTED — normalized match |
| Refunds to original method plus incorrect assertion gift cards are redeemable for cash | NEEDS_REVIEW | MIXED — two independently evaluated clauses |

### What is still wrong or unresolved

- On the harder handbook, supported recall is unchanged at 8/18. Correct free-form paraphrases (active/passive phrasing, synonyms, rewording) and multi-source deductions generally remain NEEDS_REVIEW. A genuinely equivalent paraphrase should be accepted only when the preservation of meaning is established.
- Five handbook contradictions still need review. For example, allowing password sharing with colleagues is not strictly aligned to the source's prohibition on sharing passwords and authentication codes with another person; detecting that conflict needs semantic/scope reasoning.
- The second-policy claim about free express shipping conflicts with an explicit offer exception, but combining the exception with the rule is unresolved. A customized-product return claim lacked lexical evidence under the current thresholds; the checker can also mark a wholly unrelated assertion about the warehouse as related because it matches a distinctive policy word.
- The narrow context rule catches neighboring, explicit restrictions, not distant exceptions or arbitrary references. It intentionally abstains rather than pretending to understand them.
- The new dataset is easier than the original (more literal assertions and two simple controlled normalizations). Its higher score must not be extrapolated to arbitrary documents. A second labeler and genuinely external holdout are needed.

## Reproduce

From project root:

```bash
python3 -m grounding_checker
python3 -m unittest discover -s tests -v
python3 -m evaluation.evaluate
python3 -m evaluation.evaluate --write-output
python3 -m grounding_checker --reference evaluation/policy.md --answer evaluation/answer.txt --json
```

Four automated test methods pass, with parameterized subtests and exact offset checks. Full claim/evidence predictions and metrics are in `phase1_1_output.json` and `phase1_1_holdout_output.json`. The original Phase 1.0 report remains in `RESULTS.md`.

## Decision for the next phase

Phase 1.1 is complete as a deterministic, explainable improvement. Avoid adding increasingly specific synonyms and hand-written rules to chase the original labels. If semantic accuracy is the next priority, evaluate a small local entailment verifier separately, then compare it against this baseline on newly human-labeled examples. Omitted required facts and question-relative off-topic classification are separate work and not part of this implementation.
