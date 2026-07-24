"""Tests for deploy/deploy.sh argument validation."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

DEPLOY_SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "deploy.sh"


def run_deploy(*args: str) -> subprocess.CompletedProcess[str]:
    """Run deploy.sh with given args, capturing output."""
    return subprocess.run(
        ["bash", str(DEPLOY_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=5,
    )


class TestDeployScriptValidation:
    """Verify deploy.sh rejects invalid inputs before reaching gcloud calls."""

    def test_missing_project_shows_error(self):
        result = run_deploy("--repo", "r", "--gcs-weights", "gs://b/p")
        assert result.returncode != 0
        assert "project" in result.stdout.lower() or "project" in result.stderr.lower()

    def test_missing_repo_shows_error(self):
        result = run_deploy("--project", "p", "--gcs-weights", "gs://b/p")
        assert result.returncode != 0
        assert "repo" in result.stdout.lower() or "repo" in result.stderr.lower()

    def test_missing_gcs_weights_shows_error(self):
        result = run_deploy("--project", "p", "--repo", "r")
        assert result.returncode != 0
        assert "gcs-weights" in result.stdout.lower() or "gcs-weights" in result.stderr.lower()

    def test_invalid_gcs_weights_uri_rejected(self):
        result = run_deploy("--project", "p", "--repo", "r", "--gcs-weights", "/local/path")
        assert result.returncode != 0
        assert "gs://" in result.stdout or "gs://" in result.stderr

    def test_unknown_argument_shows_usage(self):
        result = run_deploy("--bogus")
        assert result.returncode != 0

    def test_help_flag_shows_usage(self):
        result = run_deploy("--help")
        assert result.returncode != 0
        assert "Usage" in result.stdout or "Usage" in result.stderr
