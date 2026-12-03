# Databricks issue detection

Requires traces stored in Unity Catalog. Use the experiment's existing
Databricks profile and experiment ID.

Launch detection to analyze the current traces; `issues:search` only lists saved issues:

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues:detect" \
  --profile <profile> --json '{}'
```

Set `DETECTION_RUN_RESOURCE` to the returned `issue_detection_run.name`:

```bash
databricks api get \
  "/api/2.0/mlflow/${DETECTION_RUN_RESOURCE}" --profile <profile>
```

Poll until a terminal state, sharing progress while waiting. Require
`ISSUE_DETECTION_RUN_STATE_SUCCEEDED` before reporting completion; the launch
response alone is insufficient. Use this endpoint to check status, not Jobs.

Retrieve the issues after completion:

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues:search" \
  --profile <profile> --json '{"view":"FULL","page_size":100}'
```

Follow `next_page_token` using `page_token`. Existing issues may retain their
original `source_id` when later detection runs update them.

To save an issue, use the returned `issue_id` from:

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues" \
  --profile <profile> --json '{
    "title": "<short issue title>",
    "description": "<observed vs expected behavior and trace evidence>",
    "status": "PENDING", "severity": "MEDIUM", "source_type": "MANUAL"
  }'
```

Report one Issues list with linked issue titles and the experiment's Issues-list
link. Use the actual host, workspace, experiment, and returned issue IDs:

- Issues list: `<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>`
- Individual issue: `<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>&selectedIssueId=<issue_id>`
