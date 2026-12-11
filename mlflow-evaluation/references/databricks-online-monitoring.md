# Score production traces on Databricks

Apply registered scorers to a sample of production traces on Databricks. Set up and verify the trace destination with `mlflow-trace-instrumentation` first.

## Configure

1. Confirm the experiment, workspace/profile, scorer owner, expected traffic, and a SQL warehouse for Databricks monitoring. Discover a usable warehouse through the authenticated workspace; ask the user only if none is available. For Unity Catalog trace locations, save it on the experiment with `mlflow.tracing.set_databricks_monitoring_sql_warehouse_id(sql_warehouse_id=..., experiment_id=...)`: the monitoring job reads the warehouse from that experiment tag (`mlflow.monitoring.sqlWarehouseId`). `MLFLOW_TRACING_SQL_WAREHOUSE_ID` configures trace reads in your own process, not the job. Confirm warehouse access before registration.
2. Run each scorer on a small, representative trace set. Check quality, latency, cost, and serialization. Built-ins and deterministic checks can often sample more traffic than expensive LLM judges. For custom scorers, verify imports and type annotations serialize in the target environment.
3. Register the scorer to the intended experiment, then **start** it with an explicit sampling configuration. Registration alone does not begin online scoring. Use `mlflow.genai.scorers`' installed `ScorerSamplingConfig` and scorer lifecycle methods; inspect signatures and current docs before running because they change across versions. MLflow retries rate-limit (429) responses with backoff, so a call can take minutes to fail. If `register()` or `start()` fails, retry at most once, then report the error to the user instead of retrying in a loop.
4. Emit a test trace, wait for asynchronous scoring, and confirm an assessment from the registered scorer appears on that trace. Check the sample rate and any assessment errors. Increase traffic gradually only after this verification. `STARTED` only means the saved sample rate is above zero. Local scorer calls, `mlflow.genai.evaluate()` results, and assessments you log yourself do not show that monitoring works.
   - After `start()`, emit test traces **outside any MLflow run** and record their IDs. Don't score or log assessments on them yourself. Traces created during an active run (`mlflow.start_run()`, `mlflow.genai.evaluate()`) carry `mlflow.sourceRun`, and monitoring skips them. At a low sample rate, emit enough traces that some are selected, or agree a higher test rate with the user; one unselected trace proves nothing.
   - Tell the user the expected wait: the job runs every 15 minutes by default, and first scores can take 15–20 minutes. Check with short commands you wait on, such as one read every 2–3 minutes, for up to about 30 minutes. A background watcher stops when your turn ends. Read only the recorded IDs. On Unity Catalog traces, each read uses the warehouse, so follow the [readback stop rules](../../mlflow-trace-instrumentation/references/databricks.md#verification).
   - Read assessments by the scorer's name. The SDK exposes it as `Assessment.name`; pandas `search_traces` rows store it as `assessment_name`, with no `name` key. See [assessment fields](../../mlflow-trace-analysis/references/trace-structure.md#assessments). The monitor's feedback carries `mlflow.assessment.scorerName` in its metadata and no `mlflow.assessment.sourceRunId`. Evaluation runs set `sourceRunId`, and feedback you log yourself has no `scorerName`, so the snippet skips both. Session scorers write to the first trace of each session.

     ```python
     # test_trace_ids: IDs recorded above; scorer_name: the registered scorer's name
     for trace_id in test_trace_ids:
         for a in mlflow.get_trace(trace_id).search_assessments(name=scorer_name, type="feedback"):
             metadata = a.metadata or {}
             if "mlflow.assessment.scorerName" in metadata and "mlflow.assessment.sourceRunId" not in metadata:
                 print(trace_id, a.value, a.error)
     ```

   - If nothing has scored after about 30 minutes, stop waiting and check, in order:
     1. The retrieved scorer's sample rate and filter.
     2. On Unity Catalog traces, the experiment's `mlflow.monitoring.sqlWarehouseId` tag.
     3. The experiment's `mlflow.latestTraceEvaluationTimestampMs` tag. If it is still missing or older than the test traces, no job run has covered them yet. A newer value shows progress, not saved scores.
     4. The latest run state and error of the job `[<experiment_id>] Trace Metrics Computation Job`. Look it up by its exact name rather than listing every job.

     Report what you find.
   - If managed monitoring still does not score, tell the user what failed. Do not edit the monitoring job's libraries, environment, compute, or tasks; that is not supported. Do not replace monitoring with in-process scoring, self-logged assessments, or your own scheduled job unless the user agrees.

## Operate

List registered scorers and their states, retrieve a named scorer, and update its sample rate deliberately. To pause scoring while keeping registration, stop it. Delete the registration only when it is no longer needed. Keep an aligned judge's version associated with its monitoring period; comparing raw scores across judge revisions is misleading. Use `mlflow-trace-metrics` for aggregated quality and cost trends, and inspect the underlying traces for failures.
