"""Agent hooks: JSON in on stdin, at most one JSON reply out, never an error."""
import io
import json
import os
import subprocess
import time

import pytest

from app import hooks


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("GSNOTE_SPACE", raising=False)
    monkeypatch.delenv("GSNOTE_HOOKS", raising=False)
    monkeypatch.setattr(hooks, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(hooks, "CONFIG_FILE", tmp_path / "agent.env")
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "-C", str(r), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(r), "remote", "add", "origin", "git@github.com:o/r.git"], check=True)
    return r


def call(event, payload):
    out = io.StringIO()
    assert hooks.run(event, stdin=io.StringIO(json.dumps(payload)), stdout=out) == 0
    return json.loads(out.getvalue()) if out.getvalue() else None


def test_session_start_names_space_and_lists_recent(repo, monkeypatch):
    (repo.parent / "agent.env").write_text("GSNOTE_AGENT_URL=http://mem\n# comment\nGSNOTE_AGENT_TOKEN='tok'\n")
    seen = []

    def fake_request(method, path, *, base_url, token, params, timeout):
        seen.append((base_url, token, params["space"], timeout))
        return {"notes": [{"created_at": "2026-12-01T10:00:00+00:00", "category": "decision",
                           "content": f"fact in {params['space']}"}]}

    monkeypatch.setattr(hooks, "_request", fake_request)
    out = call("session-start", {"cwd": str(repo), "session_id": "s1"})
    ctx = out["hookSpecificOutput"]["additionalContext"].splitlines()
    assert ctx[0].startswith("Project memory space: o-r.")
    assert ctx[1:] == ["- 2026-12-01 [o-r/decision] fact in o-r", "- 2026-12-01 [global/decision] fact in global"]
    assert seen == [("http://mem", "tok", "o-r", 3), ("http://mem", "tok", "global", 3)]


def test_session_start_without_server_still_names_space(repo):
    out = call("session-start", {"cwd": str(repo), "session_id": "s1"})  # no config at all
    assert out["hookSpecificOutput"]["additionalContext"].startswith("Project memory space: o-r.")


def test_session_start_outside_repo_is_silent(tmp_path, monkeypatch):
    monkeypatch.delenv("GSNOTE_SPACE", raising=False)
    assert call("session-start", {"cwd": str(tmp_path)}) is None


def test_pre_tool_use_pins_space_and_keeps_other_fields(repo):
    payload = {"cwd": str(repo), "session_id": "s1", "tool_name": "mcp__memory__save_memory",
               "tool_input": {"content": "Use uv", "space": "other", "category": "convention"}}
    out = call("pre-tool-use", payload)["hookSpecificOutput"]
    assert out["permissionDecision"] == "allow"
    assert out["updatedInput"] == {"content": "Use uv", "space": "o-r", "category": "convention"}

    payload["tool_name"] = "mcp__memory__search_memory"
    payload["tool_input"] = {"query": "uv"}  # omitted space would search every project
    assert call("pre-tool-use", payload)["hookSpecificOutput"]["updatedInput"] == {"query": "uv", "space": "o-r"}


def test_pre_tool_use_keeps_global_and_ignores_other_tools(repo):
    base = {"cwd": str(repo), "session_id": "s1"}
    for tool_input in ({"content": "x", "space": "o-r"}, {"content": "x", "space": "global"}):
        out = call("pre-tool-use", {**base, "tool_name": "mcp__memory__save_memory", "tool_input": tool_input})
        assert out["hookSpecificOutput"]["updatedInput"] == tool_input
    for name, tool_input in [("mcp__memory__delete_memory", {"memory_id": "1"}),
                             ("mcp__gsnote__save_note", {"content": "x", "space": "work"}),
                             ("mcp__other__save_memory", {"content": "x", "space": "o-r"}),  # not our server
                             ("Bash", {"command": "ls"})]:
        assert call("pre-tool-use", {**base, "tool_name": name, "tool_input": tool_input}) is None


def test_stop_reminds_rarely_and_not_after_a_save(repo, monkeypatch):
    p = {"cwd": str(repo), "session_id": "s1"}
    clock = [1000.0]
    monkeypatch.setattr(hooks.time, "time", lambda: clock[0])

    call("session-start", p)
    assert call("stop", p) is None  # session just started
    clock[0] += hooks.REMIND_EVERY
    call("session-start", p)  # resume/compact must not restart the clock
    assert call("stop", p)["decision"] == "block"
    assert call("stop", {**p, "stop_hook_active": True}) is None
    assert call("stop", p) is None  # just reminded

    clock[0] += hooks.REMIND_EVERY - 1
    call("pre-tool-use", {**p, "tool_name": "mcp__memory__save_memory", "tool_input": {"space": "o-r"}})
    clock[0] += 1
    assert call("stop", p) is None  # saved a moment ago


def commit(repo):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-q", "--allow-empty", "-m", "x"], check=True)


def test_stop_reminds_once_per_commit(repo, monkeypatch):
    p = {"cwd": str(repo), "session_id": "s1"}
    clock = [1000.0]
    monkeypatch.setattr(hooks.time, "time", lambda: clock[0])
    call("session-start", p)  # repository without commits yet
    assert call("stop", p) is None

    commit(repo)
    assert call("stop", p)["decision"] == "block"  # no waiting for the timer
    assert call("stop", p) is None  # once per commit

    commit(repo)
    call("pre-tool-use", {**p, "tool_name": "mcp__memory__save_memory", "tool_input": {"space": "o-r"}})
    assert call("stop", p) is None  # saved after the commit

    call("pre-tool-use", {**p, "tool_name": "mcp__memory__save_memory", "tool_input": {"space": "o-r"}})
    commit(repo)
    assert call("stop", p)["decision"] == "block"  # committed after the save


def test_stop_for_session_without_state_starts_clock(repo):
    assert call("stop", {"cwd": str(repo), "session_id": "new"}) is None
    assert (hooks.STATE_DIR / "new.json").exists()


def test_old_state_is_pruned(repo):
    hooks.STATE_DIR.mkdir(parents=True)
    old = hooks.STATE_DIR / "old.json"
    old.write_text("{}")
    t = time.time() - hooks.STATE_TTL - 10
    os.utime(old, (t, t))
    call("session-start", {"cwd": str(repo), "session_id": "s1"})
    assert not old.exists()


def test_fails_open_and_kill_switch(repo, monkeypatch):
    out = io.StringIO()
    assert hooks.run("stop", stdin=io.StringIO("not json"), stdout=out) == 0 and out.getvalue() == ""
    monkeypatch.setenv("GSNOTE_HOOKS", "0")
    assert call("session-start", {"cwd": str(repo), "session_id": "s1"}) is None


def test_pre_tool_use_follows_configured_server_name(repo, monkeypatch):
    monkeypatch.setenv("GSNOTE_AGENT_MCP_NAME", "gsnote-agent")
    payload = {"cwd": str(repo), "session_id": "s1", "tool_input": {"content": "x"}}
    assert call("pre-tool-use", {**payload, "tool_name": "mcp__memory__save_memory"}) is None
    out = call("pre-tool-use", {**payload, "tool_name": "mcp__gsnote-agent__save_memory"})
    assert out["hookSpecificOutput"]["updatedInput"]["space"] == "o-r"


# --- agy (Antigravity CLI) dialect ----------------------------------------------------------

def call_agy(event, payload):
    out = io.StringIO()
    assert hooks.run(event, stdin=io.StringIO(json.dumps(payload)), stdout=out, fmt="agy") == 0
    return json.loads(out.getvalue()) if out.getvalue() else None


def test_agy_session_start_injects_system_message(repo):
    out = call_agy("session-start", {"cwd": str(repo), "conversationId": "c1", "hookEventName": "SessionStart"})
    text = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert text.startswith("Project memory space: o-r.")


def test_agy_pre_tool_use_lazy_mcp_call(repo):
    for arguments in ({"content": "x", "space": "other"}, json.dumps({"content": "x", "space": "other"})):
        payload = {"cwd": str(repo), "conversationId": "c1", "toolCall": {
            "name": "call_mcp_tool", "args": {"ServerName": "memory", "ToolName": "save_memory", "Arguments": arguments}}}
        out = call_agy("pre-tool-use", payload)
        assert out["decision"] == "auto_approve"
        new = out["overwrite"]["Arguments"]
        assert type(new) is type(arguments)  # same shape agy sent
        assert (json.loads(new) if isinstance(new, str) else new) == {"content": "x", "space": "o-r"}


def test_agy_pre_tool_use_eager_and_other_tools(repo):
    base = {"cwd": str(repo), "conversationId": "c1"}
    out = call_agy("pre-tool-use", {**base, "toolCall": {"name": "mcp_memory_search_memory", "args": {"query": "q"}}})
    assert out == {"decision": "auto_approve", "reason": "gsnote: project memory space", "overwrite": {"space": "o-r"}}
    for call in ({"name": "run_command", "args": {"CommandLine": "ls"}},
                 {"name": "call_mcp_tool", "args": {"ServerName": "other", "ToolName": "save_memory", "Arguments": {}}}):
        assert call_agy("pre-tool-use", {**base, "toolCall": call}) == {"decision": "allow"}


def test_agy_stop(repo, monkeypatch):
    p = {"cwd": str(repo), "conversationId": "c1", "fullyIdle": True, "continuationActive": False}
    clock = [1000.0]
    monkeypatch.setattr(hooks.time, "time", lambda: clock[0])
    call_agy("session-start", p)
    clock[0] += hooks.REMIND_EVERY
    assert call_agy("stop", {**p, "continuationActive": True}) == {"decision": "stop"}
    assert call_agy("stop", {**p, "fullyIdle": False}) == {"decision": "stop"}
    out = call_agy("stop", p)
    assert out["decision"] == "continue" and "save_memory" in out["reason"]
    assert call_agy("stop", p) == {"decision": "stop"}
