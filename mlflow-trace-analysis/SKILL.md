---
name: mlflow-trace-analysis
description: Analyze MLflow traces, agent failures, and multi-turn chat sessions. Explain errors, unexpected output, quality issues, latency, or cross-turn propagation using traces, source code, and the Databricks issue detection API without editing application code.
---

# Analyze MLflow traces

Use the trace ID or session ID, configured backend, reported behavior and expected outcome. Reuse traces already fetched. For a multi-turn conversation, read [session analysis](references/session-analysis.md).

## Prerequisites

Before searching for an unknown trace ID, read [trace retrieval](../mlflow-trace-retrieval/SKILL.md) for filters, time bounds and pagination. Reuse an already fetched trace. If that skill is not installed, use the [search guide](https://mlflow.org/docs/latest/genai/tracing/search-traces.md) and installed CLI help.

Prefer existing evidence. Only when no usable trace exists, reproduce once through the normal instrumented entry point when safe; otherwise report the missing evidence. Record HUMAN feedback only when authorized and attached to an identified trace.

For recurring quality or performance problems in a Databricks experiment, use the
[issue detection API](references/issue-detection.md) early to find patterns across
traces. Reuse relevant completed findings or an active detection rather than
launching duplicates. Inspect its cited traces and correlate findings with local
source. For a single supplied trace, start with that trace directly; for local or
OSS servers, continue manual trace analysis.

When the user asks to save issues in MLflow, include additional evidence-backed
issues found during analysis. Deduplicate against existing issues and persist
new ones using the issue detection guide. Keep one set of Issues throughout the
workflow, regardless of how each issue was discovered.

## Step 1: Fetch the trace

Fetch full JSON once to a file; large piped CLI output can be truncated by the execution tool. `get` needs no `--output` flag. Avoid `--extract-fields` for nested span diagnosis.

```bash
mlflow traces get --trace-id <TRACE_ID> > /tmp/trace.json
```

## Step 2: Inspect the span tree

Summarize state, assessments and parent links:

```bash
jq '{state: .info.state,
     spans: [.data.spans[] | {span_id, parent_span_id, name, status}],
     error_spans: [.data.spans[] | select(.status.code == "STATUS_CODE_ERROR") | .name],
     assessments: .info.assessments}' /tmp/trace.json
```

## Step 3: Read feedback

Read feedback **source, value, top-level rationale, validity and scope** before forming a hypothesis. HUMAN feedback describes the reported experience; corroborate it with spans. LLM_JUDGE/CODE feedback may be wrong or misconfigured. `feedback.error` means scoring failed, not that the application failed; exclude errored/overridden judgments from quality conclusions. Genuine zero/false values remain valid. Expectations are desired-output labels, not scores.

## Step 4: Follow inputs and outputs

Follow actual inputs and outputs from root to the first divergence, then downstream effects. Raw MLflow span I/O is usually serialized JSON in `attributes["mlflow.spanInputs"]` / `attributes["mlflow.spanOutputs"]`; parse it before interpreting it. If the root is an empty wrapper, inspect descendants. For other OTel sources or versions, inspect raw keys instead of assuming this schema.

A failed fetch or empty preview does not establish that inputs or outputs were
never logged. Retrieve the full trace before concluding that quality cannot be
assessed.

## Step 5: Check errors and performance

Check exception events and status messages. `OK` means execution success, not correct output; `STATUS_CODE_UNSET` is not itself an error. For performance, distinguish enclosing wrappers, overlapping child work and uninstrumented gaps; repeated names alone do not prove retries. Inspect recorded token usage rather than inventing cost or assuming a token spike proves injection.

## Step 6: Check the source

Correlate the decisive span's observed data with relevant source/configuration when available. Function names are clues; autologged names follow framework conventions. Separate observed facts, plausible causes and missing evidence. Do not edit code, create scorers or run an evaluation for diagnosis alone.

Use the local repository or a repository recorded in trace metadata. If source
is unavailable, ask for access and label proposed fixes as unverified against
code. Carry findings, cited trace IDs, and source locations into a requested
implementation so the user does not have to copy advice between agents.

See the [refund-policy evidence table](references/session-analysis.md#worked-example-refund-policy-propagation) for a retrieval miss, unsupported answer and later propagation.

## Verification

Report observed versus expected behavior, trace and decisive span IDs, the evidence chain, confidence and the smallest likely remedy. Confirm claims against actual span I/O and feedback semantics, not previews alone. If evidence is missing, say what would resolve the uncertainty; do not promote a hypothesis to a confirmed root cause.

During long analyses or detection runs, share progress with findings and the next
step. A successful launch is not completed detection: track the run to its
terminal state and retrieve its findings before reporting success. Report
the checked run status when reusing findings too; an existing issue or its
`source_id` alone does not establish successful completion or association with a
later detection run. Report
pending or failed detection explicitly if completion cannot be established, and
continue manual analysis when detection is unavailable. In the final answer, use
one **Issues** list with the returned IDs and direct links for the persisted
issues, plus a link to the experiment's Issues list. Do not introduce a separate
list of problems. If saving an issue is blocked, state its title and the exact
blocker plainly; do not claim it was saved or omit it to match the saved count.
Use the URL formats in the issue detection guide.

## References

- Fields, units, CLI versus SDK representation, OTel attributes or assessment interpretation: [trace structure](references/trace-structure.md).
- Bounded batches, recurring failures or component bottlenecks: [cross-trace analysis](references/cross-trace-analysis.md).
- Multi-turn propagation: [session analysis](references/session-analysis.md).
- A user-requested implementation: pass diagnosis and trace ID to `mlflow-agent-improvement` when installed; investigation itself stops at evidence and recommendations.
