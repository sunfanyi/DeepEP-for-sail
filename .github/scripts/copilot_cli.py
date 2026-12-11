import json
import os
import re
import subprocess
import tempfile


def diagnostic_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,80}", value):
        return "unknown"
    tokens = (os.environ.get("GITHUB_TOKEN"), os.environ.get("GH_TOKEN"))
    if any(token and token in value for token in tokens):
        return "redacted"
    return value


def final_response(output):
    events = [json.loads(line) for line in output.splitlines() if line.strip()]
    replies = []
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise ValueError("Copilot returned an invalid event")
        event_type = event["type"]
        if event_type == "user.message":
            continue
        data = event.get("data", {})
        if not isinstance(data, dict):
            raise ValueError("Copilot returned invalid event data")
        requests = data.get("toolRequests") or []
        if event_type.startswith("tool.execution_") or requests:
            names = [data.get("toolName")] if event_type.startswith("tool.execution_") else []
            if isinstance(requests, list):
                names.extend(request.get("name") for request in requests[:3] if isinstance(request, dict))
            tools = ", ".join(sorted({diagnostic_name(name) for name in names})) or "unknown"
            raise ValueError("Copilot request must not execute tools "
                             f"(event={diagnostic_name(event_type)}, tools={tools})")
        content = data.get("content")
        if event_type == "assistant.message" and isinstance(content, str) and content.strip():
            replies.append(content)
    if not replies:
        raise ValueError("Copilot did not return a response")
    return replies[-1]


def ask(prompt):
    with tempfile.TemporaryDirectory(prefix="deepep-classify-") as directory:
        result = subprocess.run(
            # An empty allowlist enables default tools instead of disabling them.
            [os.environ["COPILOT_CLI"], "--no-auto-update", "-s", "--no-ask-user",
             "--no-custom-instructions", "--disable-builtin-mcps", "--available-tools=none",
             "--deny-tool=shell", "--deny-tool=write",
             "--no-color", "--stream", "off", "--output-format", "json",
             "--log-level", "error", "--log-dir", directory],
            cwd=directory, input=prompt, capture_output=True, text=True, timeout=300,
            env={"PATH": os.environ.get("PATH", ""), "COPILOT_HOME": directory,
                 "COPILOT_AUTO_UPDATE": "false", "GITHUB_TOKEN": os.environ["GITHUB_TOKEN"],
                 "CI": "true", "NO_COLOR": "1"})
    if result.returncode:
        raise RuntimeError(f"Copilot request failed (exit {result.returncode}); rerun the workflow")
    return final_response(result.stdout)
