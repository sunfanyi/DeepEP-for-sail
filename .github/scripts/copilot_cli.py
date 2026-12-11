import json
import os
import subprocess
import tempfile


def final_response(output):
    events = [json.loads(line) for line in output.splitlines()
              if line.strip() and not line.lstrip().startswith('{"type":"user.message",')]
    if any(event.get("type") == "tool.execution_start" or event.get("data", {}).get("toolRequests")
           for event in events):
        raise ValueError("Copilot request must not execute tools")
    replies = [event["data"]["content"] for event in events
               if event.get("type") == "assistant.message"
               and event.get("data", {}).get("content", "").strip()]
    if not replies:
        raise ValueError("Copilot did not return a response")
    return replies[-1]


def ask(prompt):
    with tempfile.TemporaryDirectory(prefix="deepep-classify-") as directory:
        result = subprocess.run(
            [os.environ["COPILOT_CLI"], "--no-auto-update", "-s", "--no-ask-user",
             "--no-custom-instructions", "--disable-builtin-mcps", "--available-tools=",
             "--no-color", "--stream", "off", "--output-format", "json",
             "--log-level", "error", "--log-dir", directory],
            cwd=directory, input=prompt, capture_output=True, text=True, timeout=300,
            env={"PATH": os.environ.get("PATH", ""), "COPILOT_HOME": directory,
                 "COPILOT_AUTO_UPDATE": "false", "GITHUB_TOKEN": os.environ["GITHUB_TOKEN"],
                 "CI": "true", "NO_COLOR": "1"})
    if result.returncode:
        raise RuntimeError(f"Copilot request failed (exit {result.returncode}); rerun the workflow")
    return final_response(result.stdout)
