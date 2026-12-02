from pathlib import Path

import pytest

from common import workspace_root


@pytest.mark.parametrize("relative_checkout", ["src", ".worktree/checkout"])
def test_workspace_root_finds_testset(tmp_path, monkeypatch, relative_checkout):
    monkeypatch.delenv("SEGGPT_WORKSPACE", raising=False)
    (tmp_path / "data/testset").mkdir(parents=True)
    checkout = tmp_path / relative_checkout
    checkout.mkdir(parents=True)

    assert workspace_root(checkout) == tmp_path


def test_workspace_root_prefers_environment(tmp_path, monkeypatch):
    (tmp_path / "data/testset").mkdir(parents=True)
    configured = tmp_path / "configured"
    monkeypatch.setenv("SEGGPT_WORKSPACE", str(configured))

    assert workspace_root(tmp_path / "src") == configured


def test_workspace_root_requires_testset_without_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("SEGGPT_WORKSPACE", raising=False)
    checkout = tmp_path / ".worktree/checkout"
    checkout.mkdir(parents=True)
    is_dir = Path.is_dir

    # The container keeps pytest's temporary directories inside the real workspace.
    monkeypatch.setattr(Path, "is_dir", lambda path: path.is_relative_to(tmp_path) and is_dir(path))

    with pytest.raises(RuntimeError, match="SEGGPT_WORKSPACE.*data/testset"):
        workspace_root(checkout)
