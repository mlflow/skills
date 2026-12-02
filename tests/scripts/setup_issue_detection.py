#!/usr/bin/env python3
"""Seed an isolated E2 experiment for the live issue detection skill eval.

Run with the lightweight mlflow-tracing package, without evaluation extras:
    python tests/scripts/setup_issue_detection.py --catalog CATALOG --schema SCHEMA \
        --output /tmp/issue-detection-seed.json

The traces are synthetic fixtures with controlled timings and known quality
problems. They are uploaded through MLflow tracing to the real workspace.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


HOST = "https://e2-dogfood.staging.cloud.databricks.com"


def seed(
    profile: str,
    output: Path,
    catalog: str,
    schema: str,
    experiment_id: str | None = None,
    user_name: str | None = None,
    warehouse_id: str | None = None,
) -> None:
    if importlib.util.find_spec("litellm") is not None:
        raise RuntimeError("Use an environment with mlflow-tracing and without LiteLLM.")

    os.environ["DATABRICKS_HOST"] = HOST
    os.environ["DATABRICKS_CONFIG_PROFILE"] = profile
    os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"

    # Check the tracing dependency before creating remote resources. No GenAI
    # evaluation or LLM judge code is used by this fixture setup.
    import mlflow
    from mlflow.entities.trace_location import UnityCatalog

    if experiment_id is None:
        if user_name is None:
            identity = subprocess.run(
                ["databricks", "current-user", "me", "--profile", profile, "--output", "json"],
                check=True, capture_output=True, text=True,
            )
            user_name = json.loads(identity.stdout)["userName"]
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        name = f"/Users/{user_name}/skill-evals/issue-detection-{timestamp}"
        subprocess.run(
            ["databricks", "workspace", "mkdirs", f"/Users/{user_name}/skill-evals", "--profile", profile],
            check=True,
        )
        created = subprocess.run(
            [
                "databricks", "api", "post", "/api/2.0/mlflow/experiments/create",
                "--profile", profile, "--json", json.dumps({"name": name}),
            ],
            check=True, capture_output=True, text=True,
        )
        experiment_id = json.loads(created.stdout)["experiment_id"]
    mlflow.set_tracking_uri(f"databricks://{profile}")
    if warehouse_id:
        os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = warehouse_id
    mlflow.set_experiment(
        experiment_id=experiment_id,
        trace_location=UnityCatalog(catalog_name=catalog, schema_name=schema),
    )
    trace_ids = []
    for index in range(8):
        start = time.time_ns() - (index + 1) * 60_000_000_000
        root = mlflow.start_span_no_context(
            name="weekly_skills_brief",
            span_type="AGENT",
            inputs={
                "task": "Write a weekly brief of Claude Code skills created in the last 7 days",
                "week": f"fixture-week-{index + 1}",
            },
            metadata={"fixture": "issue-detection-skill-eval", "synthetic": "true"},
            start_time_ns=start,
        )
        offset = 0
        skills = []
        for skill_index, (age_days, duration_ms) in enumerate([(2, 4000), (120, 4100), (300, 4000)]):
            skill = {"name": f"skill-{skill_index + 1}", "age_days": age_days}
            fetch = mlflow.start_span_no_context(
                name="fetch_readme",
                span_type="TOOL",
                parent_span=root,
                inputs={"repository": f"fixture/skill-{skill_index + 1}"},
                start_time_ns=start + offset * 1_000_000,
            )
            offset += duration_ms
            fetch.end(outputs=skill, end_time_ns=start + offset * 1_000_000)
            skills.append(skill)
        root.end(
            outputs={"brief": "This week's new skills", "skills": skills},
            end_time_ns=start + offset * 1_000_000,
        )
        trace_ids.append(root.trace_id)
    mlflow.flush_trace_async_logging()
    manifest = {
        "host": HOST, "profile": profile, "experiment_id": experiment_id,
        "trace_ids": trace_ids, "fixture": "synthetic traces on a live E2 backend",
        "trace_location": f"{catalog}.{schema}", "warehouse_id": warehouse_id,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="e2-dogfood")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--experiment-id")
    parser.add_argument("--warehouse-id")
    parser.add_argument("--user-name", help="Reuse an already resolved Databricks user name")
    args = parser.parse_args()
    seed(
        args.profile, args.output, args.catalog, args.schema,
        args.experiment_id, args.user_name, args.warehouse_id,
    )
