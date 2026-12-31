# agent-eval-framework

![CI](https://github.com/TushGoel/agent-eval-framework/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-52%20passing-brightgreen)

An evaluation library for LLM agents: accuracy, baseline regression checks, staged learning loop; baselines in memory.

Run a suite of test cases against an agent function, summarise accuracy and latency, compare the result with a stored baseline, and accumulate corrections that are promoted only after repeated confirmation. Also includes a parallel runner, a flaky-case detector, and simple RAG and agentic (tool/plan) metrics.

---

## The Problem → Solution → Impact

| | |
|---|---|
| **Problem** | Teams ship agent updates (new model, new prompt, new tools) with no systematic way to know if the agent got better or worse. Silent regressions reach users. |
| **Solution** | Define test cases once, run them on every agent update, compare against a baseline, and return a `RegressionReport` that a CI step can use to fail the build. |
| **Result** | Each agent update gets an accuracy score and a pass/fail regression check against the previous run. |

---

## System Design

```mermaid
graph LR
    subgraph Define
        A[📋 EvalSuite<br/>named · versioned<br/>test cases + judge fn]
    end

    subgraph Evaluate
        B[🤖 Agent Function<br/>any callable] --> C[⚙️ Evaluator<br/>runs agent vs suite]
        B --> PE[⚡ ParallelEvaluator<br/>thread pool]
        B --> FD[🎲 FlakyDetector<br/>N runs per case]
        C --> D[📊 EvalResult × N<br/>passed · failed · latency]
        PE --> D
        D --> E[📈 MetricSummary<br/>accuracy · mean / p95 latency]
    end

    subgraph Gate
        E --> F{🔍 RegressionDetector<br/>current vs in-memory baseline}
        F -->|accuracy drop > 5pp<br/>OR p95 latency > budget| G[RegressionReport<br/>has_regression=True]
        F -->|within thresholds| H[RegressionReport<br/>has_regression=False]
        F -->|first run| I[📌 Set Baseline]
        G --> CI[examples/cicd_gate.py<br/>exits non-zero]
    end

    A --> C
    A --> PE
    A --> FD
    R[🗂️ SuiteRegistry<br/>enroll · get latest]
    L[🔁 LearningLoop<br/>candidate → confirmed → promoted]
    M[🧪 RAG + agentic metrics<br/>relevancy · faithfulness · recall<br/>tool correctness · plan adherence]
```

`SuiteRegistry`, `LearningLoop`, and the RAG/agentic evaluators are standalone: they are not called by `Evaluator` or `RegressionDetector`. The caller wires them in (see the learning-loop CI example below).

---

## Layer Breakdown

| Layer | Component | What It Does |
|-------|-----------|-------------|
| **Definition** | `EvalSuite` | Named, versioned collection of test cases with a pluggable judge function |
| **Registry** | `SuiteRegistry` | Enroll suites by `name@version`; `get(name)` returns the last version in string sort order |
| **Execution** | `Evaluator` | Runs any callable agent against a suite, captures pass/fail + latency per case |
| **Execution** | `ParallelEvaluator` | Same, with a thread pool; calls `agent(case.input)` (one dict argument, unlike `Evaluator`) |
| **Stability** | `FlakyDetector` | Runs each case N times; `flaky_case_ids()` lists cases that both passed and failed |
| **Measurement** | `MetricSummary` | Accuracy, mean and p95 (nearest-rank) latency. `avg_tokens` is always 0 from `Evaluator`, which does not fill `tokens_used` |
| **Gating** | `RegressionDetector` | Compares current run to an in-memory baseline; returns a `RegressionReport` with `has_regression` |
| **Quality Signal** | `EvalResult` | Per-case output: expected vs actual, pass/fail, latency, error details |
| **RAG metrics** | `AnswerRelevancyEvaluator`, `FaithfulnessEvaluator`, `ContextualRecallEvaluator` | TF-IDF / word-overlap scores, no LLM judge |
| **Agentic metrics** | `ToolCorrectnessEvaluator`, `PlanAdherenceEvaluator` | Compare the tools an agent called and the steps it took with the expected ones |
| **Self-improvement** | `LearningLoop` | Accumulate corrections → validate across N runs → export promoted ones as Markdown |

---

## Regression Detection in Action (illustrative)

```
Agent v1 (baseline):   Accuracy: 94.0% | p95: 380ms  → ✅ Ship
Agent v2 (new prompt): Accuracy: 96.0% | p95: 290ms  → ✅ Ship (improvement)
Agent v3 (new model):  Accuracy: 81.0% | p95: 420ms  → 🚫 has_regression=True
                       Accuracy dropped 13.0% (threshold: 5.0%)
```

## The Problem

Three things go wrong when teams skip structured agent evaluation:

1. **Silent regressions** — a prompt change improves one task but breaks three others; no one notices until users complain
2. **No baseline** — teams can't answer "is this agent better or worse than last week?"
3. **Manual spot-checks** — engineers eyeball outputs instead of running systematic measurement

This framework addresses all three.

## How It Works

```
Define EvalSuite            Run Evaluator           Check Regression
(cases + judge fn)    →    (agent vs suite)    →    (current vs baseline)
       │                         │                         │
  EvalCase × N             EvalResult × N           RegressionReport
  expected output          passed/failed             has_regression
  risk tags                latency per case
```

## Quick Start

```python
from src.suite import EvalSuite, EvalCase
from src.evaluator import Evaluator
from src.regression import RegressionDetector

def my_agent(incident: str) -> str:
    # call your LLM here; this stub is used for the output shown below
    if "down" in incident:
        return "sev1"
    return "sev2" if "latency" in incident else "sev3"

# 1. Define your eval suite
suite = EvalSuite(name="triage-agent", version="1.0")
suite.add_case(EvalCase("c1", {"incident": "Service is down"}, "sev1"))
suite.add_case(EvalCase("c2", {"incident": "High latency observed"}, "sev2"))
suite.add_case(EvalCase("c3", {"incident": "Minor config drift"}, "sev3"))

# 2. Run your agent against it
evaluator = Evaluator()
results, summary = evaluator.run(my_agent, suite)
print(summary)
# Accuracy: 100.0% (3/3) | Latency mean=0ms p95=0ms | Avg tokens: 0

# 3. Detect regressions before shipping
detector = RegressionDetector(accuracy_drop_threshold=0.05)
report = detector.check("triage-agent", summary)
if report.has_regression:
    raise RuntimeError(f"Regression detected: {report}")
```

## Key Components

### EvalSuite

A named, versioned collection of test cases with a judge function:

```python
suite = EvalSuite(
    name="my-agent",
    version="2.1",
    # Default: exact match. Override with semantic or LLM-as-judge:
    judge=lambda expected, actual: expected.lower() in actual.lower()
)
```

### Evaluator

Runs any callable agent against a suite. Agents are plain Python functions — no SDK lock-in. `Evaluator` calls `agent(**case.input)`, so the parameter names must match the keys of each case's `input` dict:

```python
# For cases like EvalCase("c1", {"query": "...", "context": "..."}, "expected")
def my_agent(query: str, context: str) -> str:
    # call your LLM here
    ...

results, summary = evaluator.run(my_agent, suite)
```

Captures: accuracy, per-case pass/fail, latency (ms), error details. Token counts are not captured (`tokens_used` stays 0).

### RegressionDetector

Compares a new eval run to a stored baseline. Configurable thresholds:

```python
detector = RegressionDetector(
    accuracy_drop_threshold=0.05,   # regression if accuracy drops >5pp
    latency_budget_ms=2000,         # regression if p95 latency >2s
)
```

On first run, the result becomes the baseline automatically. Baselines are held in memory on the detector instance, so a new process starts with no baseline; to compare across CI runs, persist the previous `MetricSummary` yourself and pass it to `set_baseline()`.

### MetricSummary

```
Accuracy: 94.0% (47/50) | Latency mean=120ms p95=380ms | Avg tokens: 0
```

(illustrative values) `mean` is the average latency; `p95` is the nearest-rank 95th percentile.

## The Learning Loop — agents that improve without retraining

A common problem in agent systems: **the agent gets something wrong, you correct it, but the correction lives in your head.** The next session starts fresh.

The `LearningLoop` solves this with a three-stage pipeline:

```python
from src.learning_loop import LearningLoop

loop = LearningLoop(min_confirmations=3, min_confidence=0.75)

# Stage 1: CANDIDATE — observed once, don't promote yet
loop.observe(
    pattern_id="timeout-classification",
    description="Agent classifies database timeouts as 'unknown error'",
    correction="Connections to port 5432 timing out → classify as 'infrastructure/database'",
    example_case="triage-case-44",
)

# Same error occurs in subsequent eval runs
loop.confirm("timeout-classification")  # run 2
loop.confirm("timeout-classification")  # run 3
loop.confirm("timeout-classification")  # run 4 — now CONFIRMED (>= 3 confirmations, >= 75% confidence)

# Stage 3: PROMOTED — export to agent context
loop.promote("timeout-classification")
print(loop.export_promoted())
# # Learned Corrections (validated, promoted)
#
# ## timeout-classification
# **Problem:** Agent classifies database timeouts as 'unknown error'
# **Correction:** Connections to port 5432 timing out → classify as 'infrastructure/database'
# **Confidence:** 100% (3 confirmations)
# **Seen in:** triage-case-44
```

**Why three stages instead of immediate promotion:**

A single eval run can produce false corrections — edge cases, mislabeled test data, or model variance. Promoting a one-off correction as a permanent rule degrades the agent for the common case.

The three-stage model requires a pattern to appear in at least `min_confirmations` independent eval runs before it can be promoted. If later evidence contradicts it (rejection count > confirmation count), it moves to REJECTED and is excluded from future promotions.

**Connecting to the deployment pipeline:**

```python
import sys

# After every eval run (evaluator, suite, detector and loop set up as above;
# the detector must already hold a baseline for suite.name)
results, summary = evaluator.run(agent, suite)
report = detector.check(suite.name, summary)

if report.has_regression:
    # Record what went wrong
    for case in results:
        if not case.passed:
            loop.observe(
                f"failure-{case.case_id}",
                description=f"input={case.input}",
                correction=f"expected {case.expected!r}, got {case.actual!r}",
            )
    sys.exit(1)  # fail the CI step

# Promote confirmed patterns and inject into next agent version
ready = loop.ready_to_promote()
for entry in ready:
    loop.promote(entry.pattern_id)
knowledge_update = loop.export_promoted()
# → write to agent's system prompt or knowledge base
```

---

## Project Structure

```
agent-eval-framework/
├── src/
│   ├── suite.py           # EvalSuite, EvalCase, SuiteRegistry
│   ├── evaluator.py       # Runs agent vs suite, collects EvalResult per case
│   ├── parallel_runner.py # ParallelEvaluator, FlakyDetector
│   ├── metrics.py         # EvalResult, MetricSummary, compute_summary
│   ├── regression.py      # RegressionDetector, RegressionReport
│   ├── rag_metrics.py     # Answer relevancy, faithfulness, contextual recall
│   ├── agentic_metrics.py # Tool correctness, plan adherence
│   └── learning_loop.py   # LearningLoop: accumulate → validate → promote
├── tests/
│   ├── test_evaluator.py
│   ├── test_metrics.py
│   ├── test_parallel_runner.py
│   ├── test_regression.py
│   ├── test_rag_metrics.py
│   ├── test_agentic_metrics.py
│   └── test_learning_loop.py
└── examples/
    ├── basic_eval.py   # Triage agent with regression simulation
    └── cicd_gate.py    # Eval as a CI step: exit 1 on regression, 2 on first run
```

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Design Decisions & Trade-offs

### 1. Three-stage learning vs immediate promotion

Immediate promotion (observe → promote) is simpler but risky. A single eval run can produce false corrections:
- Test data that was mislabeled
- Model variance on a specific input
- An edge case that conflicts with the common case

The three-stage model requires `min_confirmations` independent observations before promotion. **The cost:** slower to benefit from corrections. **The benefit:** every promoted rule has evidence behind it, not just a single session's data.

**The minimum confirmation count (default: 3) should scale with your eval cadence.** If you run evals daily, 3 confirmations = 3 days before promotion. If you run on every PR, 3 confirmations might happen in a day. Set it based on how quickly you want to respond vs how much false-promotion risk you're willing to accept.

---

### 2. Confidence score: confirmations / (confirmations + rejections)

The confidence score is a simple ratio, not a Bayesian update or weighted average. This is intentional:

- **Simple to reason about:** 3 confirms + 1 reject = 75% confidence. Everyone on the team understands this.
- **Rejection matters:** A pattern confirmed 100 times with 100 rejections has 50% confidence — correctly flagged as uncertain.
- **No decay:** Older observations count the same as recent ones. If you need recency weighting, add a timestamp and decay old votes before computing confidence.

---

### 3. Export format: Markdown for agent injection

`export_promoted()` produces a Markdown document, not JSON or a structured type. This is because the most common use is injecting the learned corrections into an agent's system prompt or knowledge base — both of which are text.

If your architecture uses structured tool responses (e.g., RAG that returns JSON), format the output differently in your application layer. The core data is on the `LearningEntry` objects directly.

## Integrating Into CI/CD

Add an eval step to your deployment pipeline:

```python
# In your CI pipeline — runs before every agent deployment
import sys

results, summary = evaluator.run(new_agent_version, suite)
report = detector.check(suite.name, summary)
if report.has_regression:
    sys.exit(1)  # a non-zero exit fails the CI step
```

`examples/cicd_gate.py` is a runnable version (`PYTHONPATH=. python examples/cicd_gate.py`). Because baselines are in memory, it reports a first run and exits 2 every time unless you load a stored baseline.

## Extending the Judge

The default judge uses exact string match. For open-ended tasks, plug in semantic similarity or LLM-as-judge:

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_judge(expected: str, actual: str) -> bool:
    similarity = util.cos_sim(
        model.encode(expected), model.encode(actual)
    ).item()
    return similarity > 0.85

suite = EvalSuite(name="my-agent", version="1.0", judge=semantic_judge)
```

## License

MIT

---

## Part of the Agentic Infrastructure Stack

| Repo | What it is |
|------|-----------|
| **[production-mcp-server](https://github.com/TushGoel/production-mcp-server)** | Identity, Cedar policy, single-use approvals and a hash-chained audit log around MCP tool calls (Python) |
| **[agent-eval-framework](https://github.com/TushGoel/agent-eval-framework)** | ← You are here: Agent evaluation: accuracy, baseline regression checks, CI gate (Python) |
| **[agent-observability](https://github.com/TushGoel/agent-observability)** | Per-run record of model calls, tool calls, eval scores and estimated cost (Python) |
| **[agent-sop-framework](https://github.com/TushGoel/agent-sop-framework)** | Define and run Standard Operating Procedures for AI agents (Python) |
| **[llm-orchestration](https://github.com/TushGoel/llm-orchestration)** | LLM gateway: failover and round-robin routing, similarity cache, RAG injection (Python) |
| **[rag-patterns](https://github.com/TushGoel/rag-patterns)** | Retrieval: multimodal ingestion, chunking, hybrid search, role-filtered retrieval, evaluation (Python) |
| **[iam-policy-scanner](https://github.com/TushGoel/iam-policy-scanner)** | Scanner that flags over-permissive IAM policies, with SARIF output (Go) |
| **[platform-observability](https://github.com/TushGoel/platform-observability)** | SLO and error-budget tracking, burn-rate alerts, tracing and metrics (Python) |
| **[kafka-patterns](https://github.com/TushGoel/kafka-patterns)** | Kafka producer and consumer patterns and LLM inference telemetry, with simulated clients (Python, Go) |
| **[terraform-patterns](https://github.com/TushGoel/terraform-patterns)** | Terraform modules, remote state with locking, CI/CD gates with production approval |
| **[workflow-orchestration-patterns](https://github.com/TushGoel/workflow-orchestration-patterns)** | CDK stack (Step Functions, SQS, Lambda, DynamoDB) and Python resilience primitives (TypeScript, Python) |
