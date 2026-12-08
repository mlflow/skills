# Score production traces on Databricks

Apply registered scorers to a sample of production traces on Databricks. Set up and verify the trace destination with `mlflow-trace-instrumentation` first.

## Configure

1. Confirm the experiment, workspace/profile, scorer owner, expected traffic, and a SQL warehouse for Databricks monitoring. Discover a usable warehouse through the authenticated workspace; ask the user only if none is available. For Unity Catalog trace locations, save it on the experiment with `mlflow.tracing.set_databricks_monitoring_sql_warehouse_id(sql_warehouse_id=..., experiment_id=...)`: the monitoring job reads only that experiment tag (`mlflow.monitoring.sqlWarehouseId`). `MLFLOW_TRACING_SQL_WAREHOUSE_ID` configures trace reads in your own process, not the job. Confirm warehouse access before registration.
2. Run each scorer on a small, representative trace set. Check quality, latency, cost, and serialization. Built-ins and deterministic checks can often sample more traffic than expensive LLM judges. For custom scorers, verify imports and type annotations serialize in the target environment.
3. Register the scorer to the intended experiment, then **start** it with an explicit sampling configuration. Registration alone does not begin online scoring. Use `mlflow.genai.scorers`' installed `ScorerSamplingConfig` and scorer lifecycle methods; inspect signatures and current docs before running because they change across versions.
4. Emit a test trace, wait for asynchronous scoring, and confirm an assessment from the registered scorer appears on that trace. Check the sample rate and any assessment errors. Increase traffic gradually only after this verification. `STARTED` only means the saved sample rate is above zero. Local scorer calls, `mlflow.genai.evaluate()` results, and assessments you log yourself do not show that monitoring works.
   - After `start()`, emit test traces **outside any MLflow run** that the sample rate and filter select, and record their IDs. Traces created during an active run (`mlflow.start_run()`, `mlflow.genai.evaluate()`) carry `mlflow.sourceRun`, and monitoring skips them.
   - Tell the user the expected wait: the job runs every 15 minutes by default, and first scores can take 15–20 minutes. Check with short commands you wait on, such as one read every 2–3 minutes, for up to about 30 minutes. A background watcher stops when your turn ends.
   - Read the assessment by the scorer's name. `Assessment.name` holds it; pandas `search_traces` rows store it as `assessment_name`, with no `name` key. Monitoring does not set `mlflow.assessment.sourceRunId`; evaluation runs do. An `error` means the scorer ran and failed. Session scorers write to the first trace of each session.

     ```python
     for trace_id in test_trace_ids:
         for a in mlflow.get_trace(trace_id).search_assessments(name=scorer_name, type="feedback"):
             from_eval = (a.metadata or {}).get("mlflow.assessment.sourceRunId")
             print(trace_id, "evaluation" if from_eval else "monitor", a.value, a.error)
     ```

   - If nothing has scored after about 30 minutes, stop waiting and check, in order:
     1. The retrieved scorer's sample rate and filter.
     2. On Unity Catalog traces, the experiment's `mlflow.monitoring.sqlWarehouseId` tag.
     3. The experiment's `mlflow.latestTraceEvaluationTimestampMs` tag. If it is missing or older than the test traces, the job has not processed them yet. It shows progress, not saved scores.
     4. The latest run state and error of the job `[<experiment_id>] Trace Metrics Computation Job`. Look it up by its exact name rather than listing every job.

     Report what you find.
   - If managed monitoring still does not score, tell the user what failed. Do not replace it with in-process scoring, self-logged assessments, or your own scheduled job unless the user agrees.

## Operate

List registered scorers and their states, retrieve a named scorer, and update its sample rate deliberately. To pause scoring while keeping registration, stop it. Delete the registration only when it is no longer needed. Keep an aligned judge's version associated with its monitoring period; comparing raw scores across judge revisions is misleading. Use `mlflow-trace-metrics` for aggregated quality and cost trends, and inspect the underlying traces for failures.
