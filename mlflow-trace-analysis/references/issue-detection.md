# Databricks issue detection

Requires traces stored in Unity Catalog. Use the experiment's existing
Databricks profile and experiment ID.

Run this sequence to analyze the current traces and retrieve the completed findings.
Searching before completion returns previously saved issues.

```bash
PROFILE=<profile>
EXPERIMENT_ID=<experiment_id>
DETECTION=$(databricks api post \
  "/api/2.0/mlflow/experiments/${EXPERIMENT_ID}/issues:detect" \
  --profile "$PROFILE" --json '{}') || exit 1
printf '%s\n' "$DETECTION"
RESOURCE=$(printf '%s' "$DETECTION" | jq -er '.issue_detection_run.name') || exit 1

while true; do
  STATUS=$(databricks api get "/api/2.0/mlflow/${RESOURCE}" --profile "$PROFILE") || exit 1
  printf '%s\n' "$STATUS"
  case $(printf '%s' "$STATUS" | jq -r '.state') in
    ISSUE_DETECTION_RUN_STATE_SUCCEEDED) break ;;
    ISSUE_DETECTION_RUN_STATE_RUNNING) sleep 20 ;;
    *) exit 1 ;;
  esac
done
databricks api post \
  "/api/2.0/mlflow/experiments/${EXPERIMENT_ID}/issues:search" \
  --profile "$PROFILE" --json '{"view":"FULL","page_size":100}'
```

Share progress while waiting. The launch response alone is insufficient; use the
returned run resource to check completion, not Jobs.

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

Report one Issues list with linked issue titles, including findings left unfixed,
and the experiment's Issues-list link. Use the actual host, workspace, experiment,
and returned issue IDs:

- Issues list: `<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>`
- Individual issue: `<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>&selectedIssueId=<issue_id>`
