"""Integration tests for Docker container packaging (Story 3.1).

These tests validate that the Docker container builds and serves correctly.
They require Docker to be available and are intended to be run manually or in CI
with Docker access. Mark with pytest marker 'docker' to skip in environments
without Docker.
"""

from __future__ import annotations

import subprocess
import time

import pytest

DOCKER_IMAGE = "bmad-serve-test:latest"
CONTAINER_NAME = "bmad-serve-test-integration"
HEALTH_URL = "http://localhost:8080/health"


def _docker_available() -> bool:
    """Check if Docker is available."""
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, timeout=10)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(
    not _docker_available(), reason="Docker not available"
)


@pytest.fixture(scope="module")
def built_image() -> str:
    """Build the Docker image once for the test module."""
    result = subprocess.run(
        ["docker", "build", "-t", DOCKER_IMAGE, "."],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"Docker build failed:\n{result.stderr}"
    return DOCKER_IMAGE


@pytest.fixture()
def container_no_gpu(built_image: str):
    """Run container without GPU, clean up after test."""
    subprocess.run(
        ["docker", "rm", "-f", CONTAINER_NAME],
        capture_output=True,
    )
    proc = subprocess.Popen(
        [
            "docker", "run", "--rm",
            "--name", CONTAINER_NAME,
            "-p", "8080:8080",
            "-e", "MODEL_WEIGHTS_GCS_PATH=",  # empty = use local/fallback
            built_image,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    # Wait for container to start
    time.sleep(5)
    yield proc
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)
    proc.terminate()


class TestCPUFallback:
    """AC #3: Container runs without GPU, falls back to CPU without crashing."""

    def test_health_returns_200_without_gpu(self, container_no_gpu):
        """Container started without --gpus should serve /health on CPU."""
        import urllib.request
        import urllib.error

        max_retries = 12
        for i in range(max_retries):
            try:
                resp = urllib.request.urlopen(HEALTH_URL, timeout=5)
                assert resp.status == 200
                return
            except (urllib.error.URLError, ConnectionRefusedError):
                if i == max_retries - 1:
                    pytest.fail(
                        f"Container did not respond to /health within {max_retries * 5}s"
                    )
                time.sleep(5)


class TestColdStart:
    """AC #2: Service starts and begins serving within 60 seconds."""

    def test_health_ready_within_60s(self, container_no_gpu):
        """Container should respond to /health within 60 seconds of start."""
        import urllib.request
        import urllib.error

        start = time.time()
        deadline = start + 60
        while time.time() < deadline:
            try:
                resp = urllib.request.urlopen(HEALTH_URL, timeout=5)
                if resp.status == 200:
                    elapsed = time.time() - start
                    print(f"Health endpoint ready in {elapsed:.1f}s")
                    return
            except (urllib.error.URLError, ConnectionRefusedError):
                time.sleep(2)
        pytest.fail("Container did not become healthy within 60 seconds")
