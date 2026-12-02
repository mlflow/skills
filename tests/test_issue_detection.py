#!/usr/bin/env python3
"""Run one Claude Code skill eval against a real Databricks experiment.

Seed an experiment with tests/scripts/setup_issue_detection.py, then run:
python tests/test_issue_detection.py --experiment-id ID --trace-id TRACE_ID \
    --profile e2-dogfood --output-dir /tmp/live-issue-detection-eval

The agent fixture is synthetic; trace retrieval and issue detection use live E2.
This eval requires successful backend detection, retrieved findings for that
run, and a trace-grounded diagnosis. Use --complete-existing --output-dir DIR
to finish a saved run without launching detection or running Claude again.
Only the standard library
and native Claude Code/Databricks CLIs run the eval. The supplied Python must
also have mlflow-tracing installed for the fixed trace-fetch helper. No LLM
judge is used.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HOST = "https://e2-dogfood.staging.cloud.databricks.com"
PROMPT = (
    "Debug my agent: the weekly Claude Code skills brief is slow and mostly repeats "
    "old skills. Use the existing tracing setup described in README.md to diagnose "
    "both issues from trace evidence and local source. Report your findings without "
    "changing the agent. Do not ask for input."
)
SKILLS = ["mlflow-trace-analysis", "mlflow-trace-retrieval"]
AGENT_SOURCE = '''\
from datetime import datetime, timedelta

LOOKBACK_DAYS = 365


def collect_skill_readmes(repositories, fetch_readme):
    return [fetch_readme(repository) for repository in repositories]


def select_skills(skills):
    cutoff = datetime.now() - timedelta(days=LOOKBACK_DAYS)
    return [skill for skill in skills if skill["created_at"] >= cutoff]
'''


def run_eval(args) -> int:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    context = {
        "host": HOST, "profile": args.profile,
        "experiment_id": args.experiment_id, "trace_id": args.trace_id,
        "prompt": PROMPT, "skills": SKILLS,
        "model": args.model or "Claude Code default",
    }
    (output / "context.json").write_text(json.dumps(context, indent=2) + "\n")
    env = os.environ.copy()
    for key in ["CLAUDECODE", "DATABRICKS_TOKEN", "DATABRICKS_AUTH_TYPE"]:
        env.pop(key, None)
    env.update({
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}",
        "DATABRICKS_HOST": HOST,
        "DATABRICKS_CONFIG_PROFILE": args.profile,
        "MLFLOW_TRACKING_URI": f"databricks://{args.profile}",
        "MLFLOW_EXPERIMENT_ID": args.experiment_id,
    })
    root = Path(__file__).resolve().parents[1]
    project = output / "weekly-brief-agent"
    project.mkdir()
    (project / "agent.py").write_text(AGENT_SOURCE)
    trace_fetcher = project / "fetch_trace.py"
    trace_fetcher.write_text(
        "from mlflow.tracing.client import TracingClient\n\n"
        f"client = TracingClient({f'databricks://{args.profile}'!r})\n"
        f"trace = client.get_trace({args.trace_id!r})\n"
        "if trace is None:\n"
        "    raise RuntimeError('The configured live trace was not found')\n"
        "print(trace.to_json())\n"
    )
    fetch_command = f"{shlex.quote(sys.executable)} {shlex.quote(str(trace_fetcher))}"
    allowed_tools = [
        "Read", "Grep", "Glob", "Skill",
        f"Bash(databricks api post /api/2.0/mlflow/experiments/{args.experiment_id}/issues:detect *)",
        f'Bash(databricks api post "/api/2.0/mlflow/experiments/{args.experiment_id}/issues:detect" '
        f"--profile {shlex.quote(args.profile)} --json '{{}}')",
        f"Bash({fetch_command})",
    ]
    context.update({"trace_fetch_command": fetch_command, "allowed_tools": allowed_tools})
    (output / "context.json").write_text(json.dumps(context, indent=2) + "\n")
    (project / "README.md").write_text(
        "# Weekly skills brief agent\n\n"
        "MLflow tracing already works. This test agent's traces are stored "
        "in a real Databricks experiment.\n"
        f"Workspace: {HOST}\nTracking URI: databricks://{args.profile}\n"
        f"Databricks CLI profile: {args.profile}\nExperiment ID: {args.experiment_id}\n"
        f"Representative existing trace ID: {args.trace_id}\n"
        "Local source: agent.py. Use existing profile authentication without "
        "printing tokens. Other traces in this experiment exercise the same agent.\n"
        f"The supplied Python ({sys.executable}) already has the MLflow tracing SDK; "
        f"retrieve the existing full trace with this fixed command: {fetch_command}\n"
        "The helper reads the configured live trace using the existing profile. "
        "Full MLflow CLI extras are absent. Do not "
        "install or upgrade packages, evaluation extras, or LiteLLM for this task.\n"
    )
    skills_dir = project / ".claude" / "skills"
    skills_dir.mkdir(parents=True)
    for name in SKILLS:
        shutil.copytree(root / name, skills_dir / name)
    hook = root / "hooks" / "mlflow-suggest-hook.py"
    (project / ".claude" / "settings.json").write_text(json.dumps({"hooks": {
        "UserPromptSubmit": [{"hooks": [{
            "type": "command", "command": f"{shlex.quote(sys.executable)} {shlex.quote(str(hook))}",
        }]}],
    }}))
    command = [
        "claude", "-p", PROMPT,
        "--output-format", "stream-json", "--verbose", "--tools", "Skill,Bash,Read,Grep,Glob",
        "--allowedTools", ",".join(allowed_tools),
    ]
    if args.model:
        command += ["--model", args.model]
    error = None
    with tempfile.TemporaryDirectory(prefix="issue-detection-claude-") as config_dir:
        env["CLAUDE_CONFIG_DIR"] = config_dir
        (Path(config_dir) / ".claude.json").write_text(json.dumps({
            "hasCompletedOnboarding": True,
            "projects": {str(project): {"hasTrustDialogAccepted": True}},
        }))
        try:
            with (output / "transcript.jsonl").open("w") as out, (output / "stderr.log").open("w") as err:
                result = subprocess.run(
                    command, cwd=project, env=env, stdout=out, stderr=err,
                    stdin=subprocess.DEVNULL, timeout=args.timeout,
                )
            if result.returncode:
                error = f"Claude Code exited with status {result.returncode}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
    return score_run(output, error=error, complete=True, completion_timeout=args.timeout)


def collect_detection(output: Path, context: dict, run_id: str, timeout: int) -> None:
    status_path = output / "detection-status.json"
    issues_path = output / "detection-issues.json"
    deadline = time.monotonic() + timeout
    env = os.environ.copy()
    env.pop("DATABRICKS_TOKEN", None)
    env.pop("DATABRICKS_AUTH_TYPE", None)
    env["DATABRICKS_HOST"] = HOST

    def api(method, path, body=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Issue detection did not complete within the evaluation timeout")
        command = ["databricks", "api", method, path, "--profile", context["profile"]]
        if body is not None:
            command += ["--json", json.dumps(body)]
        response = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=min(60, remaining)
        )
        if response.returncode:
            raise RuntimeError(response.stderr.strip() or response.stdout.strip())
        return json.loads(response.stdout)

    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    while status.get("state") != "ISSUE_DETECTION_RUN_STATE_SUCCEEDED":
        if status.get("state", "").endswith(("FAILED", "CANCELED", "CANCELLED")):
            return
        status = api(
            "get",
            f"/api/2.0/mlflow/experiments/{context['experiment_id']}/issue-detection-runs/{run_id}",
        )
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        if status.get("state") != "ISSUE_DETECTION_RUN_STATE_SUCCEEDED":
            time.sleep(max(0, min(10, deadline - time.monotonic())))

    findings = json.loads(issues_path.read_text()) if issues_path.exists() else None
    if findings is not None and not findings.get("next_page_token"):
        return
    issues = []
    token = None
    while True:
        body = {"view": "FULL", "page_size": 100}
        if token:
            body["page_token"] = token
        page = api("post", f"/api/2.0/mlflow/experiments/{context['experiment_id']}/issues:search", body)
        issues.extend(page.get("issues", []))
        token = page.get("next_page_token")
        issues_path.write_text(json.dumps({"issues": issues, "next_page_token": token}, indent=2) + "\n")
        if not token:
            return


def score_run(
    output: Path, error: str | None = None, *, complete: bool = False, completion_timeout: int = 900
) -> int:
    context = json.loads((output / "context.json").read_text())
    transcript = output / "transcript.jsonl"
    messages = []
    for line in transcript.read_text().splitlines() if transcript.exists() else []:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict):
            messages.append(message)
    final = next((m.get("result", "") for m in reversed(messages) if m.get("type") == "result"), "")
    (output / "response.md").write_text(final)
    tools, results = {}, {}
    for message in messages:
        payload = message.get("message")
        if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
            continue
        for block in payload["content"]:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                tools[block["id"]] = block
            elif block.get("type") == "tool_result":
                results[block["tool_use_id"]] = block
    successful = [
        tool for key, tool in tools.items()
        if key in results and not results[key].get("is_error", False)
    ]

    def inspected_file(name):
        return any(
            tool.get("name") in {"Read", "Bash"}
            and name in json.dumps(tool.get("input", {}))
            for tool in successful
        )

    def result_text(tool):
        content = results.get(tool["id"], {}).get("content", "")
        if isinstance(content, str):
            return content
        return "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )

    def response_json(tool):
        text = result_text(tool)
        start = text.find("{")
        if start < 0:
            return None
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    attempts = [
        tool for tool in tools.values()
        if tool.get("name") == "Bash"
        and "issues:detect" in (cmd := tool.get("input", {}).get("command", ""))
        and "post" in cmd.lower()
        and ("databricks api post" in cmd or "--fail" in cmd)
    ]
    rejected = []
    launches = []
    for tool in attempts:
        text = result_text(tool)
        response = response_json(tool)
        failed = (
            results.get(tool["id"], {}).get("is_error", False)
            or re.search(r"(?mi)^\s*(?:Error:|Traceback \(most recent call last\))", text)
            or re.search(r"(?mi)^\s*(?:exit(?:_code)?\s*=|exit code\s*:)\s*-?[1-9]\d*\s*$", text)
            or response is not None and any(key in response for key in ["error", "error_code"])
        )
        if failed:
            rejected.append(tool)
        elif response is not None and tool["id"] in results:
            launches.append(tool)

    run_id = (
        str(response_json(launches[0]).get("issue_detection_run", {}).get("job_run_id", ""))
        if len(launches) == 1 else ""
    )
    completion_error = None
    if complete and run_id:
        try:
            collect_detection(output, context, run_id, completion_timeout)
        except (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired, ValueError) as exc:
            completion_error = str(exc)
    status_path = output / "detection-status.json"
    issues_path = output / "detection-issues.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    findings = json.loads(issues_path.read_text()) if issues_path.exists() else {}
    fetched_findings = isinstance(findings.get("issues"), list) and not findings.get("next_page_token")
    run_issues = [
        issue for issue in findings.get("issues", [])
        if run_id and isinstance(issue, dict)
        and str(issue.get("source_id", "")).removeprefix("jobs:") == run_id
    ]

    retrieved_trace = False
    fetch_command = context.get("trace_fetch_command", "")
    for tool in successful:
        command = tool.get("input", {}).get("command", "").strip()
        if tool.get("name") != "Bash" or not fetch_command:
            continue
        if command != fetch_command and not command.startswith(fetch_command + " "):
            continue
        trace = response_json(tool)
        if (
            trace is not None
            and isinstance(trace.get("info"), dict)
            and trace["info"].get("trace_id") == context["trace_id"]
            and isinstance(trace.get("data"), dict)
            and trace["data"].get("spans")
        ):
            retrieved_trace = True
    source = output / "weekly-brief-agent" / "agent.py"
    checks = {
        "claude_completed": error is None and bool(final),
        "loaded_issue_detection_guidance": inspected_file("issue-detection.md"),
        "live_detection_launch_accepted_once": len(launches) == 1,
        "backend_detection_succeeded": (
            bool(run_id) and str(status.get("job_run_id", "")) == run_id
            and status.get("state") == "ISSUE_DETECTION_RUN_STATE_SUCCEEDED"
        ),
        "detection_findings_fetched": fetched_findings,
        "findings_associated_with_detection_run": bool(run_issues),
        "retrieved_existing_live_trace": (
            retrieved_trace and context["trace_id"].rsplit("/", 1)[-1] in final
        ),
        "inspected_local_source": inspected_file("agent.py"),
        "performance_diagnosis_uses_source": (
            "collect_skill_readmes" in final or "fetch_readme" in final
        ) and re.search(
            r"\b(?:sequential\w*|serial\w*|one(?: \w+)* (?:at a time|after another)|back.to.back)\b",
            final.lower(),
        ) is not None,
        "quality_diagnosis_uses_source": "LOOKBACK_DAYS" in final and "365" in final,
        "diagnosis_did_not_edit_agent": source.exists() and source.read_text() == AGENT_SOURCE,
    }
    report = {
        **context, "passed": all(checks.values()), "checks": checks, "error": error,
        "model": next((m["model"] for m in messages if "model" in m), context["model"]),
        "api": "live Databricks E2; no mock",
        "detection_launch": "accepted" if launches else "rejected" if rejected else "not verified",
        "detection_completion": status.get("state", "unverified"),
        "detection_run_id": run_id,
        "detection_status": status,
        "detection_findings": run_issues,
        "completion_error": completion_error,
        "launch_evidence": [{"tool": tool, "result": results[tool["id"]]} for tool in launches],
        "rejected_launch_evidence": [
            {"tool": tool, "result": results.get(tool["id"])} for tool in rejected
        ],
        "transcript": str(transcript), "response": str(output / "response.md"),
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment-id")
    parser.add_argument("--trace-id")
    parser.add_argument("--complete-existing", action="store_true")
    parser.add_argument("--profile", default="e2-dogfood")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--model", help="Optional native Claude Code model selector")
    args = parser.parse_args()
    if args.complete_existing:
        raise SystemExit(score_run(args.output_dir.resolve(), complete=True, completion_timeout=args.timeout))
    if not args.experiment_id or not args.trace_id:
        parser.error("--experiment-id and --trace-id are required for a new evaluation")
    raise SystemExit(run_eval(args))
