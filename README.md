# Grounded or not

A local checker for AI-generated customer-support answers. Given a policy document and an answer, it identifies claims, checks them against the policy, and returns a verdict with the original evidence and an explanation. It can also check whether an answer omitted explicitly required facts.

## Run it

Extract the repository and open a terminal in its root. Python 3.10+ is the only prerequisite (Python 3.12 recommended). On Windows, `py -3.12 run.py` is the equivalent invocation if the Python launcher is installed (same commands and flags).

```bash
python run.py
python run.py --verify
```

The first command runs seven examples with a summary followed by claim-level evidence: supported, unsupported, partially supported, contradicted, off-topic, incomplete and a paraphrase. The second runs automated tests and the deterministic benchmark. Neither needs network access or dependencies. For your own UTF-8 text or Markdown files:

```bash
python run.py --reference examples/support_policy.md --answer examples/incomplete_answer.txt --required-facts examples/required_facts.txt
```

`--required-facts` is optional (one standalone assertion per line). Add `--json` for structured output, including the full demo batch (e.g. `python run.py --json > report.json`). JSON keeps evidence offsets, line numbers and reasons; setup messages go to stderr. PDF documents need text extraction first.

The Python interface is equally simple:

```python
from grounding_checker import check_answer, check_answer_with_coverage

report = check_answer(reference_text, answer_text)
# Optional: also evaluate a question-specific checklist.
report = check_answer_with_coverage(reference_text, answer_text, required_facts)
```

## How it works

I chose a deterministic first layer because policy details such as deadlines, eligibility and negation matter more than superficial similarity. The checker splits the answer into claims, retrieves relevant policy sentences using in-memory TF-IDF, and applies rules for wording, quantities, polarity and local conditions. Each verdict includes evidence, line numbers and a reason where available.

| Claim verdict | Meaning |
|---|---|
| `SUPPORTED` | Matching evidence establishes the claim. |
| `CONTRADICTED` | The policy contains conflicting evidence. |
| `UNSUPPORTED` | The checker found no support; this does not prove the claim is false. |
| `NEEDS_REVIEW` | Related evidence is ambiguous or insufficient for a safe decision. |

An overall verdict summarizes the claims. Completeness is assessed separately: a fully grounded answer can still omit important facts. The checklist is first verified against the policy, then checked against the answer; a fact counts as covered only when the matching answer claim is itself supported. The off-topic example uses the existing grounding verdict rather than implying that the checker understands the customer's intent.

### Optional semantic mode

Literal and rule-based checks miss legitimate paraphrases. To address this without replacing the core, I added an opt-in local semantic fallback: MiniLM embeddings retrieve candidates and DeBERTa natural language inference scores whether a policy sentence entails or contradicts an unresolved claim. Explicit numerical and context safeguards still apply. No API key, paid service, LLM generation or vector database is needed.

Run the full semantic demonstration with one command:

```bash
python run.py --semantic
```

The launcher creates or reuses `.venv`, installs the pinned dependencies if missing, and downloads/checks the model cache (about 205 MB on first run). No environment activation is needed. Later runs reuse verified assets; no weights are included in the ZIP. Semantic mode requires Python 3.11+ and an x86-64 CPU with AVX2. Setup and actual inference were tested on Python 3.12/Linux; Windows paths are supported by the launcher but not independently tested. If network access or hardware prevents setup, the default checker still runs. Inference is local with ONNX telemetry disabled. See the [technical evaluation](evaluation/PHASE_1_2_RESULTS.md) for the gates and model choices.

## What I verified

Rather than relying only on the demo, I asked Codex to create six realistic fictional policies with 39 answers and 196 labeled original sentences. Four additional policies were frozen before semantic implementation; two were reserved for the final evaluation.

| Metric | Rules only | With semantic fallback |
|---|---:|---:|
| Exact label matches | 78/196 | 102/196 |
| Supported recall | 30/90 | 48/90 |
| Contradiction recall | 19/60 | 25/60 |
| Needs review | 93 | 73 |
| Incorrect supported labels | 0 | 0 |

A fresh ZIP extraction passed all 11 applicable dependency-free tests and all 13 tests with semantic inference. First-time environment creation, package installation, cached model reuse and batch JSON were verified. The semantic enhancement corrected 24 labels without breaking a previously correct baseline result on these fixtures. The reserved split improved from 18/64 to 26/64. Abstentions count as misses, not correct predictions. Reproduce the full test suite and both-mode benchmark with:

```bash
python run.py --semantic --verify
```

Results, original policies, labels and the [final validation notes](evaluation/FINAL_VALIDATION.md) are included. These are assistant-authored fixtures, not independently labeled production data. The low recall is a real limitation; the figures are not a general accuracy claim.

## Limitations and future direction
The current system deliberately favors conservative, explainable verdicts over aggressive semantic inference. It can struggle with complex claims, cross-section policy dependencies, implicit conditions, numerical reasoning and paraphrases that require deeper contextual understanding. Completeness checking also relies on explicitly supplied required facts rather than automatically understanding the customer's question.

Given more time, I would evolve the system along the following directions:
- Claim decomposition and contextual reasoning: Improve atomic claim extraction, condition recognition and verification against evidence distributed across multiple policy sections.
- Question-aware evaluation: Introduce dedicated relevance and completeness assessment to distinguish off-topic assertions, missing information, unsupported additions and factual contradictions.
- LLM-assisted verification: Introduce a structured LLM-based reasoning layer for ambiguous claims that the deterministic and NLI layers cannot confidently resolve, while retaining evidence traceability and deterministic safeguards.
- Evaluation and calibration: Build an independently human-labeled dataset using real-world policy documents and customer-support conversations. Measure claim-level precision, recall, evidence attribution and abstention behavior.
- Production readiness: Evaluate the trade-offs between accuracy, latency and inference cost, allowing the system to escalate complex claims to more capable verification models selectively.
I intentionally deferred these enhancements to keep the submission aligned with the scope of the assignment.

## How I used Codex
I took ownership of the architecture, technical direction, scope and acceptance criteria, using Codex as a research, implementation and validation partner.

Throughout development, I challenged its initial proposals, questioned overly simplistic verification strategies, rejected unnecessary infrastructure and pushed for realistic policy documents instead of isolated toy examples. I directed the transition from deterministic verification to a guarded semantic fallback, while insisting on broader validation datasets, reserved evaluation cases and regression testing before accepting each enhancement.

Codex assisted with researching industry approaches, exploring existing implementations, translating architectural decisions into code and executing experiments. I drove the iterative refinement of the solution, including decisions about what to implement, what to defer and where additional complexity was no longer justified.