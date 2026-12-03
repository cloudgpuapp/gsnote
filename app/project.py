"""Project space for agent memory: one space per git repository, the same on every host.

Used by the CLI and agent hooks, so stdlib only (no app.db import).
"""
import hashlib
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

# Mirrors app.spaces: [a-z0-9][a-z0-9-]{0,31}
MAX_LEN = 32
RESERVED = {"default", "global"}

_SCP_RE = re.compile(r"^(?:[^@/]+@)?[^:/]+:(?!//)(.+)$")  # [user@]host:owner/repo


def project_space(cwd: str | os.PathLike = ".") -> str | None:
    """Space for the repository containing cwd, or None outside a git repository.

    Precedence: GSNOTE_SPACE env, `git config gsnote.space`, origin remote path, then
    `local-<repo dir>` for repos without a usable remote (not stable across hosts).
    Raises ValueError for an override that is not a valid, non-reserved space name.
    """
    override = os.environ.get("GSNOTE_SPACE", "").strip()
    if override:
        return _checked(override)
    if _git(cwd, "rev-parse", "--git-dir") is None:
        return None
    override = _git(cwd, "config", "--get", "gsnote.space")
    if override:
        return _checked(override)
    remote = _git(cwd, "remote", "get-url", "origin")
    path = remote_path(remote) if remote else None
    if path:
        return _slug(path)
    common = _git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")
    # Parent of the common .git dir: the main checkout, shared by all worktrees.
    return _slug("local-" + Path(common).parent.name.lower()) if common else None


def head_commit(cwd: str | os.PathLike = ".") -> str | None:
    """Commit checked out in cwd, or None (not a repository, or no commits yet)."""
    return _git(cwd, "rev-parse", "HEAD")


def remote_path(url: str) -> str | None:
    """Lowercased repository path of a remote URL ("owner/repo", "group/sub/repo").

    The host and any credentials are dropped so ssh, https and host aliases agree.
    None for local remotes (file:// or a filesystem path).
    """
    url = url.strip()
    if "://" in url:
        parts = urlsplit(url)
        if parts.scheme == "file":
            return None
        path = parts.path
    else:
        m = _SCP_RE.match(url)
        if not m:
            return None  # local path
        path = m.group(1)
    path = path.strip("/").removesuffix(".git").strip("/").lower()
    return path or None


def _slug(path: str) -> str | None:
    name = re.sub(r"[^a-z0-9]+", "-", path).strip("-")
    if len(name) > MAX_LEN:
        # Readable prefix + hash of the full path keeps long names unique.
        name = name[:MAX_LEN - 7].rstrip("-") + "-" + hashlib.sha1(path.encode()).hexdigest()[:6]
    return name if name and name not in RESERVED else None


def _checked(name: str) -> str:
    slug = re.sub(r"[\s_]+", "-", name.strip().lower())
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", slug) or slug in RESERVED:
        raise ValueError(f"invalid project space override: {name!r}")
    return slug


def _git(cwd, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
