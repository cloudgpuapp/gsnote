"""gsnote CLI: thin client over the HTTP API (see app/main.py). Stdlib only."""
import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from app.project import project_space

DEFAULT_URL = "http://localhost:8000"


class CliError(Exception):
    pass


def _request(method: str, path: str, *, base_url: str, token: str | None,
             body: dict | None = None, params: dict | None = None, timeout: float | None = None):
    url = base_url.rstrip("/") + path
    if params:
        url += "?" + urlencode({k: v for k, v in params.items() if v is not None})
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except ValueError:
            pass
        raise CliError(f"{e.code} from server: {detail}") from e
    except URLError as e:
        raise CliError(f"cannot reach {base_url}: {e.reason}") from e
    except OSError as e:
        raise CliError(f"connection to {base_url} failed: {e}") from e


CONFIG_DIR = Path.home() / ".config" / "gsnote"


def _config(args) -> dict[str, str]:
    """URL and token: flags, then environment, then ~/.config/gsnote/notes.env (agent.env with --agent)."""
    if args.agent:
        file, url_key, token_key = CONFIG_DIR / "agent.env", "GSNOTE_AGENT_URL", "GSNOTE_AGENT_TOKEN"
    else:
        file, url_key, token_key = CONFIG_DIR / "notes.env", "GSNOTE_URL", "API_TOKEN"
    values = {}
    if file.exists():
        for line in file.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                values[key.strip()] = value.strip().strip("\"'")
    return {"url": args.url or os.environ.get(url_key) or values.get(url_key) or DEFAULT_URL,
            "token": args.token or os.environ.get(token_key) or values.get(token_key, "")}


def _require_token(args) -> str:
    token = _config(args)["token"]
    if not token:
        raise CliError("no API token: set API_TOKEN, pass --token or put it in ~/.config/gsnote/notes.env")
    return token


def _base_url(args) -> str:
    return _config(args)["url"]


def _emit(args, payload, human) -> None:
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        human(payload)


def cmd_health(args) -> None:
    url = _base_url(args)
    payload = _request("GET", "/health", base_url=url, token=None)
    _emit(args, payload, lambda p: print(f"{p.get('status', 'ok')}  {url}"))


def cmd_add(args) -> None:
    content = args.content
    if content in (None, "-"):
        content = sys.stdin.read().strip()
    if not content:
        raise CliError("empty note: pass content as an argument or via stdin")
    payload = _request("POST", "/capture", base_url=_base_url(args),
                       token=_require_token(args),
                       body={"content": content, "source": args.source, "space": args.space,
                             "category": args.category})
    _emit(args, payload, lambda p: print(f"saved {p['id']} [{p['space']}]"))


def cmd_search(args) -> None:
    payload = _request("GET", "/search", base_url=_base_url(args),
                       token=_require_token(args),
                       params={"q": args.query, "space": args.space, "category": args.category,
                               "since": args.since, "until": args.until, "top_k": args.top_k,
                               "broad": "true" if args.broad else None})

    def human(p):
        for note in p["notes"]:
            print(f"{note['created_at'][:10]}  [{note['space']}/{note['category']}]  "
                  f"{note['content']}  ({note['id']})")
        if not p["notes"]:
            print("no notes found")

    _emit(args, payload, human)


def cmd_spaces(args) -> None:
    payload = _request("GET", "/spaces", base_url=_base_url(args),
                       token=_require_token(args))

    def human(p):
        for sp in p:
            print(f"{sp['space']}\t{sp['notes']}")
        if not p:
            print("no spaces yet")

    _emit(args, payload, human)


def cmd_export(args) -> None:
    payload = _request("GET", "/export", base_url=_base_url(args),
                       token=_require_token(args))
    out = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w") as f:
            f.write(out + "\n")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(out)


def cmd_delete(args) -> None:
    payload = _request("DELETE", f"/notes/{quote(args.id, safe='')}", base_url=_base_url(args),
                       token=_require_token(args))
    _emit(args, payload, lambda p: print(f"deleted {p['deleted']}"))


def cmd_import(args) -> None:
    raw = sys.stdin.read() if args.file == "-" else open(args.file).read()
    try:
        body = json.loads(raw)
    except ValueError as e:
        raise CliError(f"not valid JSON: {e}") from e
    payload = _request("POST", "/import", base_url=_base_url(args),
                       token=_require_token(args), body=body)
    _emit(args, payload,
          lambda p: print(f"imported {p['imported']}, skipped {p['skipped']}"))


def cmd_project_space(args) -> None:
    try:
        space = project_space(args.path)
    except ValueError as e:
        raise CliError(str(e)) from e
    if space is None:
        raise CliError(f"no project space for {args.path} (not a git repository?)")
    print(space)


def cmd_hook(args) -> None:
    from app import hooks  # imported here: hooks imports this module

    sys.exit(hooks.run(args.event, fmt=args.format))


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", help=f"server URL (env GSNOTE_URL, default {DEFAULT_URL})")
    common.add_argument("--token", help="API token (env API_TOKEN)")
    common.add_argument("--json", action="store_true", help="print raw API response")
    common.add_argument("--agent", action="store_true",
                        help="use the agent-memory instance (GSNOTE_AGENT_URL/TOKEN, ~/.config/gsnote/agent.env)")

    parser = argparse.ArgumentParser(prog="gsnote", description="CLI for the gsnote HTTP API")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("health", parents=[common], help="check server health")
    p.set_defaults(func=cmd_health)

    p = sub.add_parser("add", parents=[common], help="capture a note")
    p.add_argument("content", nargs="?", help="note text ('-' or omitted reads stdin)")
    p.add_argument("--space", default="default")
    p.add_argument("--category", default="note")
    p.add_argument("--source", default="cli")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("search", parents=[common],
                       help="search notes (no query = list newest matching notes)")
    p.add_argument("query", nargs="?")
    p.add_argument("--space", help="only this space (default: all spaces)")
    p.add_argument("--category")
    p.add_argument("--since", help="YYYY-MM-DD or ISO-8601 datetime (inclusive)")
    p.add_argument("--until", help="YYYY-MM-DD or ISO-8601 datetime (inclusive)")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--broad", action="store_true",
                   help="skip the relevance filter (open-ended questions spanning many notes)")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("spaces", parents=[common], help="list spaces with note counts")
    p.set_defaults(func=cmd_spaces)

    p = sub.add_parser("export", parents=[common], help="export all notes as JSON")
    p.add_argument("-o", "--output", help="output file (default stdout)")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("delete", parents=[common], help="permanently delete a note")
    p.add_argument("id")
    p.set_defaults(func=cmd_delete)

    p = sub.add_parser("import", parents=[common], help="import notes from an export file")
    p.add_argument("file", help="export JSON file ('-' reads stdin)")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("project-space", help="print the agent-memory space for a git repository")
    p.add_argument("path", nargs="?", default=".")
    p.set_defaults(func=cmd_project_space)

    p = sub.add_parser("hook", help="coding-agent hook for agent memory (reads the hook JSON on stdin)")
    p.add_argument("event", choices=["session-start", "pre-tool-use", "stop"])
    p.add_argument("--format", choices=["claude", "agy"], default="claude",
                   help="hook JSON dialect: claude (Claude Code, Codex) or agy (Antigravity CLI)")
    p.set_defaults(func=cmd_hook)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
