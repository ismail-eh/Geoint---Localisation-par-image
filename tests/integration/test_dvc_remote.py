"""Checks that this machine can push data to the shared DVC remote and pull it back."""

import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
REMOTE = "minio"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (REPO / ".dvc" / "config.local").exists(),
        reason="DVC credentials are not configured, see the README",
    ),
]


def dvc(*args: str, cwd: Path) -> None:
    result = subprocess.run(["dvc", *args], cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, f"dvc {' '.join(args)} failed:\n{result.stderr}"


@pytest.fixture
def workspace(tmp_path: Path):
    """A throwaway DVC project with this repo's remote settings and its own remote folder."""
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    dvc("init", cwd=tmp_path)
    for name in ("config", "config.local"):
        shutil.copy(REPO / ".dvc" / name, tmp_path / ".dvc" / name)
    url = f"s3://geoint-dvc/selftest/{uuid.uuid4()}"
    dvc("remote", "modify", "--local", REMOTE, "url", url, cwd=tmp_path)
    yield tmp_path
    # Nothing is tracked any more, so this empties the test's own remote folder.
    (tmp_path / "sample.dvc").unlink(missing_ok=True)
    dvc("gc", "--workspace", "--cloud", "--force", cwd=tmp_path)


def test_push_then_pull_restores_the_data(workspace: Path):
    sample = workspace / "sample"
    sample.mkdir()
    contents = {f"{i}.bin": uuid.uuid4().bytes for i in range(3)}
    for name, data in contents.items():
        (sample / name).write_bytes(data)

    dvc("add", "sample", cwd=workspace)
    dvc("push", cwd=workspace)

    # Move every local copy away, so the data can only come from the remote.
    sample.rename(workspace / "sample-original")
    (workspace / ".dvc" / "cache").rename(workspace / "cache-original")
    dvc("pull", cwd=workspace)

    assert {p.name: p.read_bytes() for p in sample.iterdir()} == contents
