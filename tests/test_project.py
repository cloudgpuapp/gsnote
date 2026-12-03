"""Project space derivation: one space per repository, the same for every clone, worktree and host."""
import subprocess

import pytest

from app.cli import main
from app.project import project_space, remote_path


@pytest.mark.parametrize("url, expected", [
    ("git@github.com:gscode1/gsnote.git", "gscode1/gsnote"),
    ("https://github.com/gscode1/gsnote.git", "gscode1/gsnote"),
    ("https://github.com/GSCode1/GSNote", "gscode1/gsnote"),
    ("https://user:t0ken@github.com/gscode1/gsnote.git/", "gscode1/gsnote"),
    ("ssh://git@github.com:22/gscode1/gsnote.git", "gscode1/gsnote"),
    ("git@github-work:gscode1/gsnote.git", "gscode1/gsnote"),  # ssh host alias
    ("gitlab.com:group/sub/repo", "group/sub/repo"),
    ("https://gitlab.com/group/sub/repo.git", "group/sub/repo"),
    ("file:///srv/git/repo.git", None),
    ("/srv/git/repo.git", None),
    ("../repo", None),
])
def test_remote_path(url, expected):
    assert remote_path(url) == expected


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("GSNOTE_SPACE", raising=False)
    r = tmp_path / "My Repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init")
    return r


def test_remote_space_same_for_subdir_worktree_and_branch(repo, tmp_path):
    git(repo, "remote", "add", "origin", "git@github.com:Gscode1/site.io.git")
    (repo / "sub").mkdir()
    wt = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", "-b", "feature", str(wt))
    assert {project_space(repo), project_space(repo / "sub"), project_space(wt)} == {"gscode1-site-io"}


def test_long_names_are_truncated_with_a_stable_hash(repo):
    git(repo, "remote", "add", "origin", "https://github.com/some-organisation/a-really-long-repository-name")
    space = project_space(repo)
    assert len(space) == 32 and space.startswith("some-organisation-a-reall-")
    git(repo, "remote", "set-url", "origin", "git@github.com:some-organisation/a-really-long-repository-name.git")
    assert project_space(repo) == space


def test_no_remote_falls_back_to_local_repo_name(repo, tmp_path):
    wt = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", "-b", "feature", str(wt))
    assert project_space(repo) == project_space(wt) == "local-my-repo"


def test_overrides_and_reserved_names(repo, monkeypatch):
    git(repo, "remote", "add", "origin", "git@github.com:o/r.git")
    git(repo, "config", "gsnote.space", "Shared_Space")
    assert project_space(repo) == "shared-space"
    monkeypatch.setenv("GSNOTE_SPACE", "from-env")
    assert project_space(repo) == "from-env"
    for bad in ("global", "default", "!!"):
        monkeypatch.setenv("GSNOTE_SPACE", bad)
        with pytest.raises(ValueError):
            project_space(repo)


def test_reserved_remote_name_is_not_used(repo):
    git(repo, "remote", "add", "origin", "/srv/git/global")  # local remote -> fallback
    assert project_space(repo) == "local-my-repo"
    git(repo, "remote", "set-url", "origin", "host:global")
    assert project_space(repo) is None


def test_outside_a_repo(tmp_path, monkeypatch):
    monkeypatch.delenv("GSNOTE_SPACE", raising=False)
    assert project_space(tmp_path) is None


def test_cli_project_space(repo, capsys):
    git(repo, "remote", "add", "origin", "git@github.com:o/r.git")
    assert main(["project-space", str(repo)]) == 0
    assert capsys.readouterr().out == "o-r\n"
    assert main(["project-space", str(repo.parent)]) == 1
