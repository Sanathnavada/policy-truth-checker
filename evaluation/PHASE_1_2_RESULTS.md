# Phase 1.2 — Hybrid grounding checker: research, implementation and validation

## Executive summary

Phase 1.2 retains the Phase 1.1 deterministic checker and adds a local, CPU-only semantic fallback for unresolved claims. The final evaluation meets the pre-registered acceptance criteria: 24 more correct labels across six policy documents, 18 more supported claims, no new false-supported or false-contradicted labels, and no baseline-correct label regressions. This demonstrates improvement on the constructed corpus, not production-grade generalization.

## Research analysis and design choices

| Existing work | What was learned / applied |
|---|---|
| [RAGChecker paper/repository](https://github.com/amazon-science/RAGChecker), [evaluator implementation](https://github.com/amazon-science/RAGChecker/blob/main/ragchecker/evaluator.py) | Claim extraction and checking should be separate. Its evaluator dispatches different verifier types, including NLI. We retained the original extractor and introduced a small optional backend rather than adding LLM extraction. |
| [SummaC, TACL 2022](https://aclanthology.org/2022.tacl-1.10/) | Entailment applied to document-length input can suffer from a granularity mismatch. Individual sentences give more traceable evidence; short windows help locate context. |
| [MiniCheck, EMNLP 2024 implementation](https://github.com/Liyan06/MiniCheck) | A specialized grounding checker scores a document/claim pair; it recommends splitting multi-sentence claims. Its binary support output and larger model/dependency options were not the desired three-way, CPU-light interface here. |
| [Sentence Transformers retrieve/rerank example](https://github.com/huggingface/sentence-transformers/blob/main/examples/sentence_transformer/applications/retrieve_rerank/README.md), [semantic-search implementation](https://github.com/huggingface/sentence-transformers/blob/main/sentence_transformers/util/retrieval.py) | Separate cheap embedding retrieval from cross-encoding candidate pairs. For one small policy, in-memory normalized vectors are sufficient; no vector store or retrieval service. |
| [HANS, ACL 2019](https://aclanthology.org/P19-1334/) | NLI can over-rely on overlap/subsequence heuristics. Guard source relevance, role/scope, and unsplit compounds instead of using model confidence as proof. |
| [EQUATE, CoNLL 2019](https://aclanthology.org/K19-1033/) | Models can struggle with numerical reasoning; retain explicit value and unit checks. |
| [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html), [telemetry/privacy documentation](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md) | Execute pretrained ONNX graphs locally without installing PyTorch. Explicitly disable telemetry and keep model downloads separate from the verification process. |

Research informed the design; the implementation is original and does not import the referenced projects. We examined public repository documentation and accessible source implementations (RAGChecker evaluator and Sentence Transformers retrieval code), model cards, ONNX artifacts and papers. No research repo source was copied into the project.

### Model selection

- Retrieval: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 384 dimensions, published quantized ONNX weights (~23 MB model graph). Mask-aware mean pooling and L2 normalization. Similarity retrieves evidence; it cannot establish factual support.
- Verification candidates: [nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small) (published quantized ONNX, ~173 MB graph, three labeled outputs) and [EttinX-nli-xs ONNX](https://huggingface.co/onnx-community/EttinX-nli-xs-ONNX) (32M parameter FP32, ~128 MB graph, MIT; label mapping from the originating model card).
- Same hybrid retrieval/primary-single-evidence gate and pilot support thresholds (0.88 forward, 0.80 reverse) on development and validation only:

| Pilot classifier | Development exact (68) | Validation exact (64) | Total exact (132) |
|---|---:|---:|---:|
| Deterministic baseline | 44 | 16 | 60 |
| Quantized DeBERTa | 49 | 23 | **72** |
| EttinX-xs FP32 | 48 | 20 | 68 |

Both pilots added no new gold-incorrect supported or contradicted labels at this stage. Choose DeBERTa for the higher observed correctness, despite its larger weight file. The final system does not require EttinX. This is a comparison on two constructed calibration sets, not a general model ranking.

### Final architecture

The lexical verifier remains a first layer. Conclusive baseline support/contradiction and protected abstentions (scope conflict, unit mismatch, changed limits/modality, etc.) remain unmodified. The hybrid path examines unresolved/lexically unsupported claims only.

- Retrieve up to five single sentences and three windows from each lexical and embedding ranking, deduplicate their individual sentences, filter candidates at dense similarity 0.40 or lexical score 0.35. Rank primarily by cosine similarity. The top dense sentence is the **only anchor** allowed to produce a decisive semantic result. Check up to five close candidates within 0.08 cosine of the anchor for disagreement.
- Bidirectional support requires forward entailment ≥0.90 and reverse entailment ≥0.80. For asymmetric entailment, a stricter alternative requires forward ≥0.985, cosine ≥0.70, lexical score ≥0.30, reverse contradiction ≤0.10 and no explicit polarity mismatch. Both routes require typed quantity compatibility, scope marker preservation, and local restriction checks.
- Contradiction requires forward ≥0.95, reverse ≥0.90, cosine ≥0.52, weighted lexical coverage ≥0.50, matching quantity signatures and explicit polarity opposition. Competing predictions or unresolvable cases abstain. Scores are uncalibrated softmax outputs, selected conservatively on calibration rather than interpreted as probabilities of correctness.
- A semantic decision does not turn an unsplit comma-linked compound or loosely connected evidence window into a blanket verdict. Multi-sentence reasoning is out of scope. The checker retains exact source and claim spans.
- NLI pairs are run individually: dynamic quantization can otherwise make logits depend on unrelated batch members. Embeddings use bounded batches, with normalized dot products. No silent truncation in NLI; an overlong pair returns no score.

The model files are pinned by repository commit and checksums. One-time setup downloads about 205 MB. Tested versions: Python 3.12.16, NumPy 2.3.5, ONNX Runtime 1.23.2, Tokenizers 0.23.3; CPU execution provider on x86-64 Linux. No PyTorch, GPU, LLM API, or vector database.

### Privacy and reliability correction

The initial environment resolved ONNX Runtime 1.32.0 and an evaluation run was interrupted after an unexpected Microsoft telemetry connection was detected. Its payload was not established; do not assume it contained policy or answer data. We replaced that runtime with a pinned earlier CPU build (1.23.2), set the documented `ORT_DISABLE_TELEMETRY=1` before importing ONNX Runtime, and disabled telemetry through the API. All reported evaluation numbers are from subsequent real local inference runs with these precautions. The setup downloader is explicit and separate. Direct syscall tracing was unavailable in the sandbox; we do not claim independently audited network isolation. No benchmark numbers from the interrupted run were counted.

## Validation design and evidence

The development data is the unchanged 45-statement handbook and 23-statement Harbor & Pine fixture. Four new fictional policies covering different support domains (3,134 words total) were prepared before coding. The 128 labels are written explicitly at original sentence granularity, including rationales and categories, rather than generated from checker predictions. Data files were frozen by [SHA-256 manifest](phase1_2/FROZEN_SHA256.json). The [protocol](phase1_2/PROTOCOL.md) sets acceptance gates and defines the separation:

| Split | Reference | Questions/cases | Labeled sentences |
|---|---|---:|---:|
| Development | Northstar employee handbook | 1 adversarial combined answer | 45 |
| Development | Harbor & Pine customer support | 6 | 23 |
| Validation | Rivermark SaaS billing | 8 | 32 |
| Validation | Cedar Vale hotel reservations | 8 | 32 |
| Reserved final | FieldKit equipment rental | 8 | 32 |
| Reserved final | Juniper library services | 8 | 32 |
| **Total** | **6 policies** | **39 answers** | **196** |

Categories cover accurate paraphrases, literal text, wrong values/units, incorrect role/negation/temporal/modality, omitted eligibility conditions, unsupported benefits and compound answers. Source structures were informed by [Atlassian refund guidance](https://support.atlassian.com/subscriptions-and-billing/docs/request-a-refund/), [Agoda booking support](https://www.agoda.com/info/contact.html?ckuid=b944513a-0bbf-49d4-95a7-5c5b146ae103), [Bragpacker damage policy](https://www.bragpacker.com/damage-policy/) and [Brandeis interlibrary loan FAQs](https://www.brandeis.edu/library/find-borrow/borrow-other-libraries/interlibrary-loan/faq.html). All amounts, terms, companies and answers are fictional; real policies were not copied.

The project compares original sentence-level labels after grouping extracted clauses. A mixture of supported and definitively contradicted/unsupported clauses is MIXED; review abstains where unresolved. There are 201 extracted claim candidates across the 196 originally labeled sentences. Exact evidence offsets and original answer spans are verified for all reports; legacy baseline outputs match the archived Phase 1.1 predictions byte-for-byte.

Model selection and safety adjustments used the development and validation sets, not the reserved rental/library set. Both original and new fixtures were authored by the coding assistant rather than independently human-labeled, so the final set is code-held-out, not independently sourced or blinded.

### Findings that changed implementation

Initial semantic runs on development/validation found real risks, not merely low scores:

1. The claim that both an upgrade and downgrade take effect immediately was falsely supported by a multi-sentence window containing both rules. We rejected decisive semantic verdicts on unsplit compounds and changed NLI verification to individual anchor sentences.
2. A correct Saver booking prepayment statement was falsely contradicted by a window also containing the different flexible-booking rule. Individual evidence now avoids pooling these different policies into one premise.
3. Evidence for otherwise gold-correct verdicts sometimes referred to a different rule (e.g., sick leave matched learning allowance, late cancellation matched no-show). We stopped selecting the highest NLI score irrespective of relevance. The strongest dense single-sentence anchor must itself pass verification; a lower-ranked related assertion cannot substitute for an unresolved primary. Reviewed the final semantic upgrades' actual evidence, not just their labels.
4. Bidirectional entailment alone was too conservative for legitimate subset paraphrases. The stricter one-way gate described above allowed additional supported claims without introducing measured regressions on development/validation.

The reserved final evaluation was executed after these changes. No decision rule was changed based on the reserved final results.

## Measured results (final implementation)

| Policy | Phase 1.1 exact | Phase 1.2 exact | Correct added |
|---|---:|---:|---:|
| Employee handbook (45) | 24 | 29 | +5 |
| Harbor & Pine (23) | 20 | 20 | 0 |
| SaaS billing (32) | 6 | 11 | +5 |
| Hotel (32) | 10 | 16 | +6 |
| Library (32, reserved) | 8 | 13 | +5 |
| Equipment rental (32, reserved) | 10 | 13 | +3 |
| **Overall (196)** | **78 (39.8%)** | **102 (52.0%)** | **+24 (+12.2 pp)** |

| Metric | Phase 1.1 | Phase 1.2 |
|---|---:|---:|
| Supported precision | 30/30 | 48/48 |
| Supported recall | 30/90 (33.3%) | 48/90 (53.3%) |
| Contradiction recall | 19/60 (31.7%) | 25/60 (41.7%) |
| Unsupported recall | 26/37 | 26/37 |
| Mixed recall | 3/9 | 3/9 |
| Needs review | 93/196 | 73/196 |
| False-supported gold labels | 0 | 0 |
| False-contradicted gold labels | 0 | 0 |
| Previously correct labels regressed | — | 0 |

The **reserved final split alone** improved from 18/64 to 26/64 exact and from 6/31 to 13/31 supported recall; no new false supported/contradicted labels or baseline-correct regressions there. All five aggregate acceptance checks passed. Correct verdicts not labeled SUPPORTED/CONTRADICTED include explicit UNSUPPORTED and MIXED; abstentions are not credited as correct.

### Phase 1.2 confusion matrix (all 196)

| Gold label | Supported | Contradicted | Unsupported | Mixed | Needs review |
|---|---:|---:|---:|---:|---:|
| Supported | 48 | 0 | 13 | 0 | 29 |
| Contradicted | 0 | 25 | 8 | 0 | 27 |
| Unsupported | 0 | 0 | 26 | 0 | 11 |
| Mixed | 0 | 0 | 0 | 3 | 6 |

### Examples newly resolved using actual inference

| Claim | Outcome | Exact supporting/conflicting passage |
|---|---|---|
| A manager must approve business travel before an employee books it. | SUPPORTED | Employees must obtain manager approval before booking business travel. |
| Remaining learning funds do not roll over to the following financial year. | SUPPORTED | Unused learning allowance does not carry forward to the next financial year. |
| A rate that covers just the room does not come with breakfast. | SUPPORTED | Room-only bookings do not include breakfast. |
| A temporary visitor pass lets visitors read on site but not check out materials. | SUPPORTED | A temporary visitor pass allows access to public reading areas and does not allow items to be borrowed. |
| The security deposit is applied toward the rental fee. | CONTRADICTED | A deposit is not a payment toward the rental fee. |
| Overdue ordinary books do not accumulate a daily fine. | SUPPORTED | Juniper does not levy daily overdue fines on ordinary books. |

The JSON results contain the exact original claims, source quotes, labels, reason codes and model scores (the last two examples are from reserved final documents). A manual inspection of the 24 new correct semantic verdicts confirmed that the selected evidence is about the corresponding policy proposition; it was not an independent audit.

### Remaining errors and limitations

- 94/196 labels are still not correctly resolved: 73 abstentions and 21 true supported/contradicted claims classified as UNSUPPORTED by the inherited fallback. There are no newly false definitive support/contradiction labels in this data, but a checker with low recall can still miss important hallucinations.
- 42 of 90 supported sentences remain unresolved; e.g., reworded exact deadlines, combining separate eligibility and refund sentences, and references to an earlier condition. The conservative gate avoids unsafe guesses at the cost of recall.
- 35 of 60 contradictions are not resolved as contradictions. Numerical conflicts with different wording, role/eligibility shifts and unrecognized semantic opposition remain challenging.
- Mixed-claim recall did not increase. The splitter still misses some independent clauses and shared subjects; the semantic layer refuses unresolved compounds rather than accepting incorrect blanket support.
- These results do not validate all possible policy documents, all factual reasoning or calibrated confidence. Gold labeling and source-span review were not independently performed.

## Reproducibility

From project root after optional dependency and weight installation:

```bash
python -m grounding_checker
python -m grounding_checker --semantic
python -m grounding_checker.models --verify
python -m unittest discover -s tests -v
RUN_SEMANTIC_TESTS=1 python -m unittest discover -s tests -v
python -m evaluation.evaluate_phase1_2 --assert-gates --write-output
```

Seven test methods passed including the real ONNX test, with parameterized subtests for original cases and deterministic/semantic safety. The no-model run skips the real-model test. On the tested CPU with two threads, the final all-suite evaluation measured ~20.4 seconds including per-case checking, plus ~1.8 seconds for model initialization (not a production latency guarantee). Dense vectors are cached for one reference; loading models is a one-time process cost. Tests verified the explicit fresh model download and checksum path. A fresh archive extraction with a newly created virtual environment (no inherited system-site packages) installed the pinned requirements, ran both CLI modes, passed all seven tests and all acceptance gates, and reproduced identical verdicts, evidence and aggregate metrics for all three splits.

Full reproducible predictions and metrics:

- [Development results](phase1_2/results_development.json)
- [Validation results](phase1_2/results_validation.json)
- [Reserved final results](phase1_2/results_final.json)
- [Aggregate acceptance gates](phase1_2/results_summary.json)

## Next direction

Phase 1.2 is complete as an optional, explainable semantic improvement. Do not add further hand-tuned rules solely to improve these fixtures. A genuinely independent gold dataset with expected evidence spans and better claim extraction is the next quality investment. Omitted required facts and question-relative off-topic classification remain Phase 2 work.
