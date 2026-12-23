# Phase 1.2 evaluation protocol (written before the semantic implementation)

## Corpus and split

- Development/regression: the unchanged 45 original handbook and 23 Harbor & Pine sentence-level labels from Phase 1.1. These may inform architecture and confidence thresholds; no gold label edits.
- New evaluation: four different full fictional policies, 32 customer questions and 128 explicitly labeled sentences. Each has distinct topics, policies and amounts. Support answers intentionally mix accurate paraphrases, literal matches, wrong numbers, incorrect roles, omissions of necessary restrictions, unsupported additions and compounds. Billing and hotel are broader validation sets; rental and library are reserved final evaluation sets. Their labels and policy text are frozen by SHA-256 before implementation. Models are pretrained, not trained on these fixtures.
- The answers and labels were written manually by the same coding assistant; there is no independent human labeler or real customer data. The examples simulate customer support and are not copied from real policies. Questions provide context for the fixture, not input to the grounding checker. Source policy structure was informed by public help pages from Atlassian (subscription cancellation/refunds), Agoda (reservation changes), Bragpacker (damage) and Brandeis University (interlibrary loan). Invented rules are not claims about those organizations.

Gold is assigned per **original sentence** before splitting. SUPPORTED means all factual components follow from the source; CONTRADICTED means the assertion explicitly conflicts with the source; UNSUPPORTED means the reference does not establish it (including missing necessary restrictions); MIXED means one or more supported components coexist with an ungrounded component. NEEDS_REVIEW remains an abstention. Compare identical groupings against the same gold across versions.

## Candidate architecture and safety gates

Keep Phase 1.1 as a working offline mode. Hybrid mode augments unresolved assertions with dense retrieval, NLI and an explicit conservative gate. Preserve conclusive existing support/contradiction results; never override local context/source-conflict or unit/limit review with a positive prediction. Use model scores only as scores, not calibrated probabilities. For support require high directional entailment, high reverse entailment as a conservative paraphrase guard, quantity compatibility and preserved adjacent restrictions. Contradictions must be strongly tied to retrieved evidence, not low-relevance noise. Competing evidence means abstain. No model training on these data. Do not tune on final rental/library fixtures.

## Acceptance criteria

1. Original tests and traceability invariants pass. Both versions run end-to-end. All new and legacy gold files remain unchanged.
2. On the development plus new evaluation sets, improved exact-label coverage by at least 10 percentage points overall and at least 8 additional supported sentences overall; compare per document as well. Review is not counted as a correct label.
3. No loss of correct definitive baseline claims due to the hybrid cascade; specifically no newly incorrect supported verdicts, and report newly incorrect contradictions separately. Investigate any regression and report remaining limitations. If a final set motivates an implementation change, mark it as no longer clean held-out data and create an additional untouched final set rather than presenting the changed score as a blind test.
4. Reproducible local model revisions, artifact hashes, CPU inference and a simple setup/run command. Report actual runtime, errors, and dependency requirements. No fake-model predictions count toward benchmark success.

Compare per-category recall, support precision, abstention count, exact label match count, false support/contradiction IDs, baseline-correct-to-hybrid-wrong transitions. Report complete JSON evidence, not just aggregate metrics.

## Recorded changes before the reserved final evaluation

Development and broader billing/hotel validation surfaced overconfident predictions from multi-sentence windows (mixed claims incorrectly supported; another rate type incorrectly presented as a contradiction). They also exposed two gold-correct verdicts whose selected passage was about the wrong policy rule. We changed the verification unit to one primary highest-dense-relevance sentence, keeping windows for retrieval only; nearby candidates can veto but not replace unresolved primary evidence. Unsplit comma-linked compounds now abstain in the semantic stage. Semantic NLI runs each pair independently to avoid dynamic-quantization batch dependence. A stricter alternative to mutual entailment permits highly aligned one-way entailment only when reverse prediction is not contradiction and all scope/quantity checks pass. These changes were made using development and validation only. The frozen rental/library labels and text were first evaluated after this selection; no decision rule was modified based on those final results.
