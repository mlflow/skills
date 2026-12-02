# Databricks issue detection

Use issue detection early when debugging recurring quality or performance
problems in a Databricks-backed MLflow experiment. It analyzes traces across
the experiment and produces findings to investigate in the agent's source.
For a single supplied trace, start with that trace. Reuse relevant recent
detection results rather than launching the same analysis again.

## Launch detection

Resolve the workspace, experiment ID, and authentication from the project's
existing tracking configuration. Use the workspace that owns the experiment;
do not assume this Databricks endpoint exists on a local or OSS MLflow server.
Keep working tracing and authentication configuration intact.

The experiment must store its traces in **Unity Catalog**. Legacy workspace
trace storage is not supported by issue detection. Inspect the experiment's
trace location before launching. If the API reports `BAD_REQUEST: Issue
detection needs an experiment that stores its traces in Unity Catalog`, explain
this prerequisite and continue manual trace analysis. Use
`mlflow-trace-instrumentation` for an authorized UC setup; do not silently
move an existing experiment or select a schema for the user.
Databricks only allows linking a UC trace destination to an experiment with no
existing traces. For an authorized transition from legacy storage, configure a
new experiment with the chosen UC location before logging its traces.

Call the REST API directly from the coding environment:

```http
POST /api/2.0/mlflow/experiments/<EXPERIMENT_ID>/issues:detect
Content-Type: application/json

{}
```

With an authenticated Databricks CLI profile for that workspace:

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues:detect" \
  --profile <matching-profile> \
  --json '{}' > ./mlflow-issue-detection.json
```

Or use an existing workspace host and token without printing the token:

```bash
curl --fail-with-body --silent --show-error \
  --request POST \
  "${DATABRICKS_HOST}/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues:detect" \
  --header "Authorization: Bearer ${DATABRICKS_TOKEN}" \
  --header 'Content-Type: application/json' \
  --data '{}' \
  --dump-header ./mlflow-issue-detection.headers \
  --output ./mlflow-issue-detection.json
```

Use the established authentication method; do not upgrade MLflow or invent an
SDK method just to invoke this endpoint. For E2 dogfood, the workspace host is
`https://e2-dogfood.staging.cloud.databricks.com`.
Save responses inside the current project so the coding environment can read
them without requesting access to paths outside its workspace.

## Track the outcome

An observed E2 launch response is:

```json
{
  "issue_detection_run": {
    "job_run_id": "<RUN_ID>",
    "name": "experiments/<EXPERIMENT_ID>/issue-detection-runs/<RUN_ID>",
    "state": "ISSUE_DETECTION_RUN_STATE_RUNNING"
  }
}
```

Preserve the returned MLflow resource name and query its status directly:

```bash
# DETECTION_RUN_RESOURCE is the issue_detection_run.name returned above.
databricks api get \
  "/api/2.0/mlflow/${DETECTION_RUN_RESOURCE}" \
  --profile <matching-profile>
```

The status response is the run object itself, without an
`issue_detection_run` wrapper. Wait for `ISSUE_DETECTION_RUN_STATE_SUCCEEDED`
before reporting successful detection. Surface failed or cancelled states.
The Jobs API returned "Run does not exist" for the ID accepted in the E2 test;
use this MLflow resource to track the run.

After successful completion, retrieve findings:

```bash
databricks api post \
  "/api/2.0/mlflow/experiments/${MLFLOW_EXPERIMENT_ID}/issues:search" \
  --profile <matching-profile> \
  --json '{"view":"FULL","page_size":100}'
```

Read `issues` and follow `next_page_token` with `page_token` until the result is
complete. Associate findings with this run through `source_id`: the E2 run
returned `jobs:<job_run_id>`. Read the actual titles, descriptions, affected
traces, and suggested fixes. Report what detection found, including when it
did not find one of the reported problems. A successful run with no matching
findings does not establish that the agent is free of issues.

Detection can take several minutes. Preserve and inspect the actual response
and any response headers. Use the run and findings APIs above, adapting to the
actual response shape. Keep credentials scoped to the workspace when
following links. Share progress while waiting, including what has been found
and what is still running.

A successful launch is not completed detection. Report a pending run as
pending, and surface permission failures, timeouts, or other errors directly.
If the response provides no usable way to retrieve results, explain that
limitation and continue inspecting traces manually. Do the same if the API is
unavailable for this workspace. Do not treat an access or retrieval failure as
evidence that the agent has no quality issues or that trace content is absent.

## Use findings to debug and fix

1. Read findings for both quality and performance when both were reported.
   Retain the affected trace IDs and relevant evidence.
2. Retrieve the full affected traces with `mlflow-trace-retrieval` and inspect
   them with `mlflow-trace-analysis`. Confirm timing bottlenecks in spans and
   quality problems in actual inputs, outputs, and tool results. An empty
   preview or a failed fetch does not mean the full trace lacks that data.
3. Inspect the local source or locate the agent's repository in trace metadata.
   Confirm how the implicated functions, tools, or retrieval logic caused the
   observed behavior. If source is inaccessible, ask for access and distinguish
   trace evidence from a fix that has been checked against code.
4. For a fix request, pass the findings, trace IDs, and source locations to
   `mlflow-agent-improvement` and implement the change in that repository. Preserve this
   context so the user does not have to copy advice between environments.
5. For regression prevention, add and run the requested evaluation or scorer
   against the fixed behavior. Detection itself does not create that coverage;
   enabling a monitor is not evidence that an evaluation ran.
