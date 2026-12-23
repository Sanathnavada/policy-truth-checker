# Grounded or not

A local checker for AI-generated customer-support answers. Given a policy document and an answer, it identifies claims, checks them against the policy, and returns a verdict with the original evidence and an explanation. It can also check whether an answer omitted explicitly required facts.

## Run it

Open a terminal in the repository root. Python 3.10+ is the only prerequisite (Python 3.12 recommended). On Windows, `py -3.12 run.py` is the equivalent invocation if the Python launcher is installed (same commands and flags).

```bash
python run.py
python run.py --verify
```

The first command runs seven examples with a summary followed by claim-level evidence: supported, unsupported, partially supported, contradicted, off-topic, incomplete and a paraphrase. The second runs the automated tests and the deterministic benchmark. Neither needs network access or dependencies. For your own UTF-8 text or Markdown files:

```bash
python run.py --reference examples/support_policy.md --answer examples/incomplete_answer.txt --required-facts examples/required_facts.txt
```

`--required-facts` is optional (one standalone assertion per line). Add `--json` for structured output, including the full demo batch (e.g. `python run.py --json > report.json`). JSON keeps evidence offsets, line numbers and reasons; setup messages go to stderr. PDF documents need text extraction first.

The same checks are available from Python:

```python
from grounding_checker import check_answer, check_answer_with_coverage

report = check_answer(reference_text, answer_text)
# Also evaluate a question-specific checklist.
report = check_answer_with_coverage(reference_text, answer_text, required_facts)
```

## Design trade-offs

The brief asks for a small checker, so the main question was how much machinery this problem warrants. I compared three levels and stopped at the second:

- **Rules and lexical retrieval only.** Cheap, explainable and dependency-free. It handles the failures that matter most in policy text (changed numbers, flipped negation, added conditions) but misses paraphrases.
- **A deterministic layer plus a small local semantic layer (chosen).** It recovers paraphrases while the rules keep the final say on quantities, negation and conditions. The models are small ONNX files that run on CPU, with no API key, PyTorch or vector database.
- **An LLM judge or vector database.** Possibly stronger on hard cases, but it adds cost, latency, non-determinism, an external dependency and weaker evidence traceability. That is more than this use case justifies, so it is listed under future direction.

Layer 1 is the default and needs no installs. Layer 2 is enabled with `--semantic`. The measured gain justified the added complexity (78 to 102 of 196 exact labels, with zero incorrect supported labels in both modes), while the remaining low recall is accepted rather than chased with heavier infrastructure.

## How it works

The checker has two layers. Layer 1 is deterministic and decides what rules can decide. Layer 2 adds local semantic verification for the claims Layer 1 would otherwise leave for review.

### Layer 1: deterministic checks

I chose a deterministic first layer because policy details such as deadlines, eligibility and negation matter more than superficial similarity. The checker splits the answer into claims, retrieves relevant policy sentences using in-memory TF-IDF, and applies rules for wording, quantities, polarity and local conditions. Each verdict includes evidence, line numbers and a reason where available.

| Claim verdict | Meaning |
|---|---|
| `SUPPORTED` | Matching evidence establishes the claim. |
| `CONTRADICTED` | The policy contains conflicting evidence. |
| `UNSUPPORTED` | The checker found no support; this does not prove the claim is false. |
| `NEEDS_REVIEW` | Related evidence is ambiguous or insufficient for a safe decision. |

An overall verdict (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED` or `NEEDS_REVIEW`) summarizes the claims. Completeness is assessed separately, because a fully grounded answer can still omit important facts. The required-facts checklist is first verified against the policy, then checked against the answer, and a fact counts as covered only when the matching answer claim is itself supported. The off-topic example uses the existing grounding verdict rather than implying that the checker understands the customer's intent.

### Layer 2: semantic verification

Layer 1 abstains with `NEEDS_REVIEW` when no rule can decide, which includes legitimate paraphrases. Layer 2 resolves those claims. MiniLM embeddings retrieve candidate passages, and a DeBERTa natural language inference model scores whether a passage entails or contradicts the claim. It acts only on claims Layer 1 left unresolved and never overrides a definitive Layer 1 verdict. The numerical and local-context safeguards still apply. Everything runs locally, with no API key, paid service, LLM generation or vector database.

Enable it with one command:

```bash
python run.py --semantic
```

The first run creates or reuses `.venv`, installs the pinned dependencies if missing, and downloads and checks the model cache (about 205 MB). No environment activation is needed, and later runs reuse the verified assets. No weights are stored in the repository. Layer 2 requires Python 3.11+ and an x86-64 CPU with AVX2. Inference runs locally with ONNX telemetry disabled. Setup and inference were tested on Python 3.12 on Linux and on Windows 11. Layer 1 needs no dependencies, so if network access or hardware prevents setup, the checker still runs without Layer 2. See the [technical evaluation](evaluation/PHASE_1_2_RESULTS.md) for the gates and model choices.

## What I verified

Rather than relying only on the demo, I used Codex to research how real policies are written online and to create six robust, realistic fictional policies with 39 answers and 196 labeled original sentences. Four additional policies were frozen before the semantic layer was implemented, and two of them were reserved for the final evaluation.

| Metric | Layer 1 | Layer 1 + 2 |
|---|---:|---:|
| Exact label matches | 78/196 | 102/196 |
| Supported recall | 30/90 | 48/90 |
| Contradiction recall | 19/60 | 25/60 |
| Needs review | 93 | 73 |
| Incorrect supported labels | 0 | 0 |

On the reserved split, exact matches improved from 18/64 to 26/64. Abstentions count as misses, not correct predictions. Reproduce the full test suite and the benchmark in both modes with:

```bash
python run.py --semantic --verify
```

The original policies, labels, results and [final validation notes](evaluation/FINAL_VALIDATION.md) are included. These are assistant-authored fixtures, not independently labeled production data. The low recall is a real limitation, and the figures are not a general accuracy claim.

## Limitations and future direction

The system deliberately favors conservative, explainable verdicts over aggressive semantic inference. It can struggle with complex claims, cross-section policy dependencies, implicit conditions, numerical reasoning and paraphrases that require deeper contextual understanding. Completeness checking also relies on explicitly supplied required facts rather than understanding the customer's question automatically.

**Where it gets it wrong.** The checker is conservative: it rarely labels an ungrounded claim as supported, but it can miss valid paraphrases and contradictions worded very differently from the policy, and it leaves those for review.

If I could change one thing first, it would be a selective LLM verification step (the third item below) for the claims both layers still leave for review, judged on whether it resolves them without introducing a single false `SUPPORTED`. Given more time, I would evolve it in these directions:

- **Claim decomposition and contextual reasoning:** improve atomic claim extraction, condition recognition and verification against evidence spread across multiple policy sections.
- **Question-aware evaluation:** add dedicated relevance and completeness assessment to distinguish off-topic assertions, missing information, unsupported additions and factual contradictions.
- **LLM-assisted verification:** add a structured LLM reasoning layer for ambiguous claims that the deterministic and semantic layers cannot confidently resolve, while keeping evidence traceability and the deterministic safeguards.
- **Evaluation and calibration:** build an independently human-labeled dataset from real policy documents and customer-support conversations, and measure claim-level precision, recall, evidence attribution and abstention behavior.
- **Production readiness:** weigh accuracy against latency and inference cost, and escalate only complex claims to more capable verification models.

I deferred these to keep this submission within the scope of the brief.
