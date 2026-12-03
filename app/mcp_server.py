"""MCP server: four thin tools over capture/retrieval/spaces, served at /mcp (see app/main.py).

GSNOTE_PROFILE picks the tool set: notes (save_note, ...) or agent (save_memory, ...). Different names let an
agent connected to both instances tell personal notes from project memory."""
from datetime import datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field

from app import capture, spaces
from app.config import get_settings
from app.db import EmbeddingConfigMismatch
from app.retrieval import MAX_TOP_K, search

INSTRUCTIONS = """\
Personal notes memory shared across the user's agents.

Saving (save_note):
- Only when the user asks to remember something or confirms a decision or fact worth keeping.
- Never save chit-chat, code, logs, secrets, or what the repo or git history already holds.
- One self-contained fact per note: names and absolute dates, not "this" or "today". Keep the user's language.
- Search first; skip duplicates.
- Space: the one the user names, else the project's default (e.g. from CLAUDE.md or AGENTS.md), else ask.

Recall (search_notes):
- Turn relative dates into since/until using the returned today and timezone.
- If notes conflict, trust the newest and mention the change."""

AGENT_INSTRUCTIONS = """\
Project memory for coding agents, shared by every agent on every host. One space per git repository.

Saving (save_memory):
- Save on your own initiative when work settles a decision, convention, gotcha or open todo that a future session in this repository would need.
- Never save chit-chat, code, logs, secrets, or what the code or git history already holds.
- One self-contained fact per memory: names and absolute dates, not "this" or "today".
- Search first; skip duplicates. When a memory is superseded, save the new one and delete the old one.
- Space: the project space given in the session context. Use "global" only for the user's cross-project preferences.
- When the user asks to note something for themselves, use their notes tools (save_note), not this server.

Recall (search_memory):
- Search the project space before decisions that may already have been made.
- If memories conflict, trust the newest and mention the change."""


def _present(note: dict) -> dict[str, Any]:
    """Compact note for the caller: always includes the created_at timestamp and local calendar date."""
    created_at = note["created_at"]
    try:
        date = datetime.fromisoformat(created_at).astimezone(ZoneInfo(get_settings().timezone)).date().isoformat()
    except ValueError:
        date = created_at[:10]
    return {
        "id": note["id"],
        "date": date,
        "created_at": created_at,
        "space": note["space"],
        "category": note["category"],
        "content": note["content"],
    }


def save_note(
    content: Annotated[
        str, Field(description="Self-contained statement with names and absolute dates, in the user's language.")
    ],
    space: Annotated[
        str, Field(description="Collection such as work, personal or a project name; created on first use.")
    ] = "default",
    category: Annotated[
        str, Field(description="Free-form label, e.g. note, idea, task, decision, meeting.")
    ] = "note",
) -> dict[str, Any]:
    """Save one note. Only when the user asks to remember something or confirms a decision worth keeping."""
    return _save(content, source="mcp", space=space, category=category)


def save_memory(
    content: Annotated[
        str, Field(description="One self-contained fact with names and absolute dates.")
    ],
    space: Annotated[
        str, Field(description='The project space from the session context, or "global" for cross-project preferences.')
    ],
    category: Annotated[
        str, Field(description="decision, convention, gotcha, todo or preference.")
    ] = "decision",
) -> dict[str, Any]:
    """Save one memory for future sessions in this project. Search first to avoid duplicates."""
    try:
        if spaces.normalize_space(space) == spaces.DEFAULT_SPACE:
            raise ValueError('Use the project space from the session context (or "global"), not "default"')
    except ValueError as e:
        raise ToolError(str(e)) from e
    return _save(content, source="agent", space=space, category=category)


def _save(content: str, *, source: str, space: str, category: str) -> dict[str, Any]:
    try:
        note = capture.capture_note(content, source=source, space=space, category=category)
    except (ValueError, EmbeddingConfigMismatch) as e:  # ToolError text reaches the calling LLM; other exceptions are masked
        raise ToolError(str(e)) from e
    return _present(note)


def search_notes(
    query: Annotated[str | None, Field(description="What to find, in natural language. Omit to list.")] = None,
    space: Annotated[str | None, Field(description="Only this space. Omit to search all.")] = None,
    category: Annotated[str | None, Field(description="Only this category.")] = None,
    since: Annotated[
        str | None,
        Field(description="Inclusive start: YYYY-MM-DD or ISO-8601 datetime, in the server timezone."),
    ] = None,
    until: Annotated[
        str | None,
        Field(description="Inclusive end: YYYY-MM-DD or ISO-8601 datetime, in the server timezone."),
    ] = None,
    limit: Annotated[int, Field(ge=1, le=MAX_TOP_K, description="Maximum notes to return.")] = 10,
    broad: Annotated[
        bool,
        Field(
            description="Set true for open-ended questions about the user's preferences, habits or "
            "history that may span many notes: skips the relevance filter so weaker matches are "
            "returned too. Default false returns only close matches."
        ),
    ] = False,
) -> dict[str, Any]:
    """Search notes by meaning and keywords. Without a query, list matching notes newest first. Returns today's date and timezone."""
    try:
        notes = search(query, space=space, category=category, since=since, until=until, top_k=limit,
                       gate=False if broad else None)
    except (ValueError, EmbeddingConfigMismatch) as e:
        raise ToolError(str(e)) from e
    now = datetime.now(ZoneInfo(get_settings().timezone))
    return {
        "today": now.date().isoformat(),
        "weekday": now.strftime("%A"),
        "timezone": get_settings().timezone,
        "notes": [_present(n) for n in notes],
    }


def list_spaces() -> list[dict]:
    """List spaces with note counts."""
    return spaces.list_spaces()


def delete_note(
    note_id: Annotated[str, Field(description="Note id from save_note or search_notes.")],
) -> dict[str, Any]:
    """Permanently delete a note by id. Only when the user asks."""
    return {"id": note_id, "deleted": capture.delete_note(note_id)}


def delete_memory(
    memory_id: Annotated[str, Field(description="Memory id from save_memory or search_memory.")],
) -> dict[str, Any]:
    """Permanently delete a memory by id, e.g. one a newer memory supersedes."""
    return {"id": memory_id, "deleted": capture.delete_note(memory_id)}


_READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
_SAVE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
_DELETE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)


def build_server(profile: str) -> MCPServer:
    """An MCP server with the tool set for this profile (see module docstring)."""
    if profile == "agent":
        server = MCPServer("gsnote-memory", instructions=AGENT_INSTRUCTIONS)
        server.add_tool(save_memory, title="Save memory", annotations=_SAVE)
        server.add_tool(search_notes, name="search_memory", title="Search memory", annotations=_READ,
                        description="Search project memory by meaning and keywords. Without a query, list "
                                    "matching memories newest first. Returns today's date and timezone.")
        server.add_tool(list_spaces, title="List spaces", annotations=_READ)
        server.add_tool(delete_memory, title="Delete memory", annotations=_DELETE)
    else:
        server = MCPServer("gsnote", instructions=INSTRUCTIONS)
        server.add_tool(save_note, title="Save note", annotations=_SAVE)
        server.add_tool(search_notes, title="Search notes", annotations=_READ)
        server.add_tool(list_spaces, title="List spaces", annotations=_READ)
        server.add_tool(delete_note, title="Delete note", annotations=_DELETE)
    return server


def new_session_manager() -> StreamableHTTPSessionManager:
    """A fresh stateless, JSON-response session manager for the HTTP transport.

    A manager can only run() once, so the app lifespan builds one per start, for the current
    GSNOTE_PROFILE. DNS-rebinding host checks are off: the endpoint is bearer-token protected and
    normally sits behind a proxy.
    """
    mcp = build_server(get_settings().profile)
    mcp.streamable_http_app(
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    return mcp.session_manager
