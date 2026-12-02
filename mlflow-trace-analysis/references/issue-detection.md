# Databricks issue detection

Use issue detection for recurring quality or performance problems in a
Databricks experiment. Reuse relevant completed results or an active run.
For one supplied trace, start with that trace directly.

When reusing a finding, read its originating run's status before finishing.
An existing issue or `source_id` alone does not prove detection completed.
Confirm `ISSUE_DETECTION_RUN_STATE_SUCCEEDED` using the status API below.

The experiment must store traces in **Unity Catalog**. Legacy workspace
storage is unsupported. Use the existing workspace, experiment, and profile;
do not migrate storage, select a schema, or upgrade MLflow just to call the API.

## Launch and read results

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues:detect" \
  --profile <profile> --json '{}'
```

The response contains `issue_detection_run.name`, `job_run_id`, and `state`.
Use the returned resource name to check status:

For a reused finding, strip `jobs:` from `source_id` and use resource name
`experiments/<experiment_id>/issue-detection-runs/<job_run_id>`.

```bash
databricks api get \
  "/api/2.0/mlflow/${DETECTION_RUN_RESOURCE}" --profile <profile>
```

The status response is the run object itself. Wait for
`ISSUE_DETECTION_RUN_STATE_SUCCEEDED`, then retrieve findings:

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues:search" \
  --profile <profile> --json '{"view":"FULL","page_size":100}'
```

Follow `next_page_token` using `page_token`. Match findings to the run through
`source_id` (`jobs:<job_run_id>`). Use the MLflow run-status API above; the
returned ID need not resolve through the Jobs API.

Share progress while waiting. Launch acceptance is not completion: report
failed, blocked, or pending detection explicitly, and continue manual analysis
when unavailable. Do not infer missing trace content from a failed fetch.

## Link the results

Include the experiment's **Issues** list in the final answer:
`<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>`.
Link every detected issue by its title, using its returned `issue_id`:
`<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>&selectedIssueId=<issue_id>`.
Use the actual host, workspace, and experiment; URL-encode query values. A raw
issue ID or API endpoint is not a user-facing issue link. Manually diagnosed
problems without a saved issue have no issue URL; label them separately rather
than inventing an ID.

Check completion with the status API and retrieve findings before the final
answer. Do not stop at launch or hand the user a Jobs command to check it.
If detection is genuinely blocked, include the Issues list link and the exact
blocker, and do not claim the detection workflow completed.

Inspect findings' full traces and correlate them with local source or the
repository recorded in trace metadata. Report which problems detection found
and which it missed. If source is inaccessible, request access and label fixes
as unverified against code. Pass findings, trace IDs, and source locations to
`mlflow-agent-improvement` for a requested fix. Detection does not create
regression evaluation or online scoring coverage.
