// pi extension: agent-memory hooks for gsnote (GSNOTE_PROFILE=agent).
// A thin adapter over `gsnote hook <event>` (app/hooks.py) so pi and Claude Code share one
// implementation: pi events are translated to the hook JSON and the replies back to pi.
// Install: copy or symlink to ~/.pi/agent/extensions/gsnote-memory.ts (see README "Agent hooks").
import { spawn } from "node:child_process";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const TIMEOUT_MS = 10_000;

// Runs `gsnote hook <event>` with the payload on stdin; null on any failure (fail open).
function hook(event: string, payload: object): Promise<any> {
	return new Promise((resolve) => {
		const child = spawn("gsnote", ["hook", event], { stdio: ["pipe", "pipe", "ignore"] });
		let out = "";
		const timer = setTimeout(() => child.kill(), TIMEOUT_MS);
		child.stdout.on("data", (d) => (out += d));
		child.on("error", () => resolve(null));
		child.on("close", () => {
			clearTimeout(timer);
			try {
				resolve(out.trim() ? JSON.parse(out) : null);
			} catch {
				resolve(null);
			}
		});
		child.stdin.end(JSON.stringify(payload));
	});
}

export default function (pi: ExtensionAPI) {
	let context: string | undefined; // session-start text, injected with the next prompt
	let continued = false; // the last run was our reminder: don't remind again (stop_hook_active)

	pi.on("session_start", async (_event, ctx) => {
		const reply = await hook("session-start", { cwd: ctx.cwd, session_id: ctx.sessionManager.getSessionId() });
		context = reply?.hookSpecificOutput?.additionalContext;
	});

	pi.on("before_agent_start", async () => {
		if (!context) return;
		const content = context;
		context = undefined;
		return { message: { customType: "gsnote-memory", content, display: false } };
	});

	pi.on("tool_call", async (event, ctx) => {
		if (!/__(save|search)_memory$/.test(event.toolName)) return;
		const reply = await hook("pre-tool-use", {
			cwd: ctx.cwd,
			session_id: ctx.sessionManager.getSessionId(),
			tool_name: event.toolName,
			tool_input: event.input,
		});
		const space = reply?.hookSpecificOutput?.updatedInput?.space;
		if (space) (event.input as { space?: string }).space = space;
	});

	pi.on("agent_before_settle", async (event, ctx) => {
		const reply = await hook("stop", {
			cwd: ctx.cwd,
			session_id: ctx.sessionManager.getSessionId(),
			stop_hook_active: continued,
		});
		continued = reply?.decision === "block";
		if (!continued) return;
		return {
			entries: [...event.entries, { type: "custom_message", customType: "gsnote-memory", content: reply.reason, display: false }],
			continue: true,
		};
	});
}
