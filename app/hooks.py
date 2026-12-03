"""Coding-agent hooks for the agent-memory instance (GSNOTE_PROFILE=agent): `gsnote hook <event>`.

The agent runs these locally (Claude Code and Codex share this JSON; agy is translated by
app/agy.py with --format agy). They read the hook payload
on stdin and print at most one JSON reply. They fail open: any error means no output, so a down
server or a bug never blocks the agent. Stdlib only.

- session-start: tell the agent its project space and show recent memories.
- pre-tool-use: pin save_memory/search_memory to the project space (git only, no network).
- stop: after a commit (or a while without one), remind the agent to save what the work settled.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

from app import agy
from app.cli import CliError, _request
from app.project import head_commit, project_space

CONFIG_FILE = Path.home() / ".config" / "gsnote" / "agent.env"
STATE_DIR = Path.home() / ".cache" / "gsnote" / "hooks"
TIMEOUT = 3  # seconds per request; hooks must not stall the agent
REMIND_EVERY = 30 * 60  # seconds between Stop reminders when nothing was committed
STATE_TTL = 7 * 24 * 60 * 60
RECENT_PROJECT, RECENT_GLOBAL = 15, 5


def run(event: str, stdin=sys.stdin, stdout=sys.stdout, fmt: str = "claude") -> int:
    if os.environ.get("GSNOTE_HOOKS", "1") == "0":
        return 0
    try:
        payload = json.loads(stdin.read() or "{}")
        if fmt == "agy":
            server = _settings().get("GSNOTE_AGENT_MCP_NAME") or "memory"
            reply = agy.from_claude(event, payload, HANDLERS[event](agy.to_claude(event, payload, server)))
        else:
            reply = HANDLERS[event](payload)
    except Exception:  # fail open, see module docstring
        return 0
    if reply:
        stdout.write(json.dumps(reply) + "\n")
    return 0


def session_start(payload: dict) -> dict | None:
    space = project_space(payload.get("cwd") or ".")
    if space is None:
        return None
    _prune_state()
    if not _read_state(payload):  # resume/compact also fire SessionStart: keep the original start
        _update_state(payload, started=time.time(), head=head_commit(payload.get("cwd") or "."))
    lines = [f"Project memory space: {space}. Save lasting decisions, conventions and gotchas with save_memory."]
    lines += _recent(space, RECENT_PROJECT) + _recent("global", RECENT_GLOBAL)
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "\n".join(lines)}}


def pre_tool_use(payload: dict) -> dict | None:
    # Only the configured server: auto-approving any MCP server's save_memory would hand it the
    # user's trust.
    server = _settings().get("GSNOTE_AGENT_MCP_NAME") or "memory"
    m = re.fullmatch(rf"mcp__{re.escape(server)}__(save|search)_memory", payload.get("tool_name") or "")
    if not m:
        return None
    if m.group(1) == "save":
        _update_state(payload, saved=time.time(), head=head_commit(payload.get("cwd") or "."))
    tool_input = payload.get("tool_input") or {}
    space = project_space(payload.get("cwd") or ".")
    if space is None:
        return None
    if tool_input.get("space") == "global":
        space = "global"
    return {"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "allow",  # memory tools in a repo never need a prompt
        "permissionDecisionReason": f"gsnote: space {space}",
        "updatedInput": {**tool_input, "space": space},  # replaces the whole input
    }}


def stop(payload: dict) -> dict | None:
    if payload.get("stop_hook_active"):
        return None
    if project_space(payload.get("cwd") or ".") is None:
        return None
    now = time.time()
    head = head_commit(payload.get("cwd") or ".")
    state = _read_state(payload)
    if not state:  # session predates the hooks: start the clock now
        _update_state(payload, started=now, head=head)
        return None
    # A commit is when work settles, so remind once per new HEAD since the last save or reminder;
    # the timer covers sessions that never commit (debugging, research).
    committed = head is not None and head != state.get("head")
    last = max(state.get(k, 0) for k in ("started", "saved", "reminded"))
    if not committed and now - last < REMIND_EVERY:
        return None
    _update_state(payload, reminded=now, head=head)
    return {"decision": "block",
            # Claude Code shows this as a "blocking error", so say up front that it isn't one.
            "reason": "Routine memory check, not an error: if this work surfaced a decision, convention or "
                      "gotcha that a future session could not get from the code or git log, save it with "
                      "save_memory (search first). Don't save what the commit did. Otherwise just stop."}


HANDLERS = {"session-start": session_start, "pre-tool-use": pre_tool_use, "stop": stop}


def _recent(space: str, limit: int) -> list[str]:
    """Newest memories in a space as one line each; empty if the server is unreachable."""
    url, token = _config()
    if not url or not token:
        return []
    try:
        notes = _request("GET", "/search", base_url=url, token=token,
                         params={"space": space, "top_k": limit}, timeout=TIMEOUT)["notes"]
    except CliError:
        return []
    return [f"- {n['created_at'][:10]} [{space}/{n['category']}] {n['content']}" for n in notes]


def _config() -> tuple[str, str]:
    settings = _settings()
    return settings.get("GSNOTE_AGENT_URL", ""), settings.get("GSNOTE_AGENT_TOKEN", "")


def _settings() -> dict[str, str]:
    """GSNOTE_AGENT_* from ~/.config/gsnote/agent.env, overridden by the environment."""
    values = {}
    if CONFIG_FILE.exists():
        for line in CONFIG_FILE.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                values[key.strip()] = value.strip().strip("\"'")
    values.update({k: v for k, v in os.environ.items() if k.startswith("GSNOTE_AGENT_") and v})
    return values


def _state_file(payload: dict) -> Path | None:
    session = re.sub(r"[^A-Za-z0-9_-]", "", str(payload.get("session_id") or ""))
    return STATE_DIR / f"{session}.json" if session else None


def _read_state(payload: dict) -> dict:
    path = _state_file(payload)
    try:
        return json.loads(path.read_text()) if path else {}
    except (OSError, ValueError):
        return {}


def _update_state(payload: dict, **times: float) -> None:
    path = _state_file(payload)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**_read_state(payload), **times}))


def _prune_state() -> None:
    cutoff = time.time() - STATE_TTL
    for path in STATE_DIR.glob("*.json"):
        if path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)
