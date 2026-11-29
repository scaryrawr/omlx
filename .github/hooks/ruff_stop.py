# SPDX-License-Identifier: Apache-2.0

import json
import subprocess


def main() -> None:
    """Return a Copilot stop verdict from the repository's Ruff checks."""
    failures = []
    for args in (("check", "."), ("format", "--check", ".")):
        command = ["uv", "run", "--no-sync", "--python", "3.12", "ruff", *args]
        label = " ".join(command)
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=60, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            failures.append(f"{label}\n{error}")
            continue
        if result.returncode:
            failures.append(
                f"{label} (exit {result.returncode})\n"
                f"{result.stdout}{result.stderr}".rstrip()
            )

    if not failures:
        print(json.dumps({"decision": "allow"}))
        return

    reason = (
        "Ruff validation failed. Fix the reported lint and formatting problems, "
        "then rerun both checks before finishing. Do not disable checks, suppress "
        "rules, or make unrelated changes. If validation cannot run, resolve the "
        "reported prerequisite with any required user approval; do not claim it "
        "passed. The hook uses --no-sync to preserve the project environment.\n\n"
        + "\n\n".join(failures)
    )
    print(json.dumps({"decision": "block", "reason": reason}))


if __name__ == "__main__":
    main()
