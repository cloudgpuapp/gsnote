"""Antigravity CLI (agy) hook format <-> the Claude Code format app/hooks.py speaks.

agy sends camelCase payloads (conversationId, toolCall.name/args, continuationActive) and expects
different replies (injectSteps, decision + overwrite, decision "continue"). MCP tools usually
arrive as call_mcp_tool with ServerName/ToolName/Arguments; servers marked eager call
mcp_<server>_<tool> directly. Stdlib only.
"""
import json


def to_claude(event: str, payload: dict, server: str) -> dict:
    """The payload app/hooks.py expects for this agy payload."""
    out = {"cwd": payload.get("cwd") or next(iter(payload.get("workspacePaths") or []), ""),
           "session_id": payload.get("conversationId")}
    if event == "pre-tool-use":
        call = payload.get("toolCall") or {}
        name, args = call.get("name") or "", call.get("args") or {}
        if name == "call_mcp_tool":
            out["tool_name"] = f"mcp__{args.get('ServerName')}__{args.get('ToolName')}"
            out["tool_input"] = _arguments(args.get("Arguments"))
        elif name.startswith(f"mcp_{server}_"):
            out["tool_name"] = f"mcp__{server}__{name.removeprefix(f'mcp_{server}_')}"
            out["tool_input"] = args
        else:
            out["tool_name"] = name
    if event == "stop":
        # Only remind when the agent is really done, and never on our own continuation.
        out["stop_hook_active"] = bool(payload.get("continuationActive")) or payload.get("fullyIdle") is False
    return out


def from_claude(event: str, payload: dict, reply: dict | None) -> dict:
    """agy's reply for what app/hooks.py answered (None = nothing to do)."""
    if event == "session-start":
        text = ((reply or {}).get("hookSpecificOutput") or {}).get("additionalContext")
        return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]} if text else {}
    if event == "pre-tool-use":
        updated = ((reply or {}).get("hookSpecificOutput") or {}).get("updatedInput")
        if updated is None:
            return {"decision": "allow"}  # defer to agy's own permission rules
        call = payload.get("toolCall") or {}
        if call.get("name") == "call_mcp_tool":
            original = (call.get("args") or {}).get("Arguments")
            # overwrite is a shallow merge into toolCall.args, so replace Arguments whole,
            # keeping the shape agy sent (object or JSON string).
            overwrite = {"Arguments": json.dumps(updated) if isinstance(original, str) else updated}
        else:
            overwrite = {"space": updated["space"]}
        return {"decision": "auto_approve", "reason": "gsnote: project memory space", "overwrite": overwrite}
    if event == "stop":
        if reply and reply.get("decision") == "block":
            return {"decision": "continue", "reason": reply["reason"]}
        return {"decision": "stop"}
    return {}


def _arguments(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}
