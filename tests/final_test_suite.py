import os
import sys
import subprocess
import pytest

# Compose a simple final test module to drive earlier deterministic tests
RUN_LIVE_TESTS = os.getenv("RUN_LIVE_TESTS", "false").lower() == "true"

# We will skip live-network wrappers by default (RUN_LIVE_TESTS must be set to True to run them)


def run_pytest_module(module_path: str) -> int:
    """Run pytest on a given module and return exit code."""
    env = os.environ.copy()
    # Ensure live tests are skipped in the subprocess by default
    env.setdefault("RUN_LIVE_TESTS", "true" if RUN_LIVE_TESTS else "false")
    cmd = [sys.executable, "-m", "pytest", "-q", module_path]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
    return proc.returncode


def test_testmode_suite_runs_first():
    """Run test_agent_testmode.py and verify it passes."""
    rc = run_pytest_module("tests/test_agent_testmode.py")
    assert rc == 0


def test_tutorial_detection_suite_runs_second():
    """Run test_agent_tutorial_detection.py and verify it passes."""
    rc = run_pytest_module("tests/test_agent_tutorial_detection.py")
    assert rc == 0


@pytest.mark.skipif(not RUN_LIVE_TESTS, reason="Skipping live network tests by default")
def test_http_mock_suite_runs_third():
    """Run test_agent_http_mock.py and verify it passes; skipped by default."""
    rc = run_pytest_module("tests/test_agent_http_mock.py")
    assert rc == 0
