# Score production traces on Databricks

Apply registered scorers to a sample of production traces on Databricks. Set up and verify the trace destination with `mlflow-trace-instrumentation` first.

## Configure

1. Confirm the experiment, workspace/profile, scorer owner, expected traffic, and a SQL warehouse for Databricks monitoring. Discover a usable warehouse through the authenticated workspace; ask the user only if none is available. Set `MLFLOW_TRACING_SQL_WAREHOUSE_ID` when the installed setup requires it. Confirm warehouse access before registration.
2. Run each scorer on a small, representative trace set. Check quality, latency, cost, and serialization. Built-ins and deterministic checks can often sample more traffic than expensive LLM judges. For custom scorers, verify imports and type annotations serialize in the target environment.
3. Register the scorer to the intended experiment, then **start** it with an explicit sampling configuration. Registration alone does not begin online scoring. Use the installed `mlflow.genai.scorers` API: `scorer.register(name=...)`, then `scorer.start(sampling_config=ScorerSamplingConfig(sample_rate=..., filter_string=...))`. Inspect signatures and current docs before running because they change across versions.
4. Emit a test trace, wait for asynchronous scoring (the monitoring job checks for new traces every 15 minutes, so allow 15–20 minutes for the first results), and confirm an assessment from the registered scorer appears on that trace. In `search_traces()` results, the scorer's name is `assessment_name`; it's `.name` only with `search_traces(return_type="list")`. Check the sample rate and any assessment errors. Increase traffic gradually only after this verification.

## Operate

List registered scorers and their states with `list_scorers()`, retrieve a named scorer with `get_scorer(name=...)`, and update its sample rate deliberately with `scorer.update(sampling_config=ScorerSamplingConfig(...))`. To pause scoring while keeping registration, call `scorer.stop()`. Delete the registration only when it is no longer needed. Keep an aligned judge's version associated with its monitoring period; comparing raw scores across judge revisions is misleading. Use `mlflow-trace-metrics` for aggregated quality and cost trends, and inspect the underlying traces for failures.

Docs: [Production monitoring](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/production-monitoring) · [Manage production scorers](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/manage-production-scorers)
