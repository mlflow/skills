# Databricks issue detection

Use issue detection for recurring quality or performance problems in a
Databricks experiment. Reuse relevant completed results or an active run.
For one supplied trace, start with that trace directly.

Check the detection run's status before reporting completion. An existing issue
or `source_id` alone does not prove detection completed or that the issue belongs
to a later run. A later run can update an existing issue while preserving its
original `source_id`.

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

For an originating run identified by `source_id`, strip `jobs:` and use resource
name `experiments/<experiment_id>/issue-detection-runs/<job_run_id>`. This checks
that originating run; it does not identify every later run that updated the issue.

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

Follow `next_page_token` using `page_token`. Search returns the experiment's
persisted issues. Do not filter out existing issues solely because their
`source_id` differs from the current run's `jobs:<job_run_id>`; inspect their
evidence for relevance. Use the MLflow run-status API above; the returned ID need
not resolve through the Jobs API.

Share progress while waiting. Launch acceptance is not completion: report
failed, blocked, or pending detection explicitly, and continue manual analysis
when unavailable. Do not infer missing trace content from a failed fetch.

## Save and report issues

When the user authorizes saving additional issues, persist every additional
issue supported by trace evidence, including issues discovered through manual
analysis. Search existing issues first and compare the behavior, root cause, and
evidence so that another example of the same issue reuses its saved ID. Do not
discard distinct issues to make the findings count match the current saved count.

Create each additional issue in the same experiment:

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues" \
  --profile <profile> --json '{
    "title": "<short issue title>",
    "description": "<observed vs expected behavior, trace IDs, spans, and supported cause>",
    "status": "PENDING",
    "severity": "MEDIUM",
    "source_type": "MANUAL"
  }'
```

Use the flat response's `issue_id`. Choose severity from `LOW`, `MEDIUM`, or
`HIGH`. Include trace evidence in the description; this does not establish a
native issue-to-trace association. Omit `source_id` and `source_run_id` for
independently discovered issues rather than attributing them to the detector.
Distinguish a hypothesis from a confirmed cause. If the API or
permissions block saving, report the affected issue and exact blocker plainly.
Do not invent an ID, imply that unsaved work was persisted, or ask again for
authorization the user already gave.

Include the experiment's **Issues** list in the final answer:
`<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>`.
Link every reported issue by its title, using its returned `issue_id`:
`<host>/ml/experiments/<experiment_id>/issues?o=<workspace_id>&selectedIssueId=<issue_id>`.
Use the actual host, workspace, and experiment; URL-encode query values. A raw
issue ID or API endpoint is not a user-facing issue link. Present one **Issues**
list whose entries correspond to persisted issue IDs and links. Explain how each
issue was found within its entry when useful; do not expose separate concepts or
lists for detector issues and manually diagnosed problems. State any save
blocker plainly without claiming the affected issue was persisted.

Check completion with the status API and retrieve findings before the final
answer. Do not stop at launch or hand the user a Jobs command to check it.
If detection is genuinely blocked, include the Issues list link and the exact
blocker, and do not claim the detection workflow completed.

Inspect findings' full traces and correlate them with local source or the
repository recorded in trace metadata. Preserve additional evidence-backed
issues found during analysis, whether or not detection found them. If source is
inaccessible, request access and label fixes
as unverified against code. Pass findings, trace IDs, and source locations to
`mlflow-agent-improvement` for a requested fix. Detection does not create
regression evaluation or online scoring coverage. Carry the user's requested
stages into that handoff, including comparable before/after traces and production
monitoring when requested; diagnosis alone does not complete those stages.
