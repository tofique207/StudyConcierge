import os
import sys
import subprocess
import json

from app.agent import StudyConciergeAgent


def run_final_test_suite():
    # Prepare the agent deterministically
    agent = StudyConciergeAgent(debug=True)
    agent.cache.clear()
    agent.test_mode = True

    # Run the final test suite module via pytest subprocess
    cmd = [sys.executable, "-m", "pytest", "-q", "tests/final_test_suite.py"]
    env = os.environ.copy()
    # Ensure live tests are disabled by default
    env.setdefault("RUN_LIVE_TESTS", "false")

    print("Running final deterministic test suite...")
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)

    # Parse pytest summary lines from stdout to get counts
    passed = skipped = failed = 0
    for line in proc.stdout.splitlines():
        if "passed" in line and "skipped" in line:
            # Example: "2 passed, 1 skipped"
            parts = [p.strip() for p in line.split(",")]
            for p in parts:
                if p.endswith("passed"):
                    passed = int(p.split()[0])
                if p.endswith("skipped"):
                    skipped = int(p.split()[0])
                if p.endswith("failed"):
                    failed = int(p.split()[0])
    print(f"Summary: {passed} passed, {skipped} skipped, {failed} failed")

    if proc.returncode == 0:
        print("All deterministic tests passed ✅")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    run_final_test_suite()
