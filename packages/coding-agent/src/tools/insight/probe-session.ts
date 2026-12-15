import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { ToolResultMessage } from "@oh-my-soup/pi-ai";
import { stripXdUrlPrefix } from "@oh-my-soup/pi-tui/tools/xd-url";
import { isRecord } from "@oh-my-soup/pi-utils";
import { Settings } from "../../config/settings";
import type { Tool, ToolSession } from "..";
import { throwIfAborted, ToolError } from "../tool-errors";
import { dispatchXdevTool, type XdevState } from "../xdev";
import { ContractTool } from "./contract";
import { ImpactTool } from "./impact";
import { ContextTool } from "./incremental";
import { SliceTool } from "./slice";
import { VerifyTool } from "./verify";

// Use one portable spelling across fixture writes, graph keys and context's path expansion.
const DEVICE = /^(?:con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[0-9¹²³])(?:\.|$)/i;

function fixturePath(value: unknown): asserts value is string {
	if (
		typeof value !== "string" ||
		value.length > 256 ||
		/^(?:@?~|@\/)|[\\:\p{Cc}<>"|?*]/u.test(value) ||
		value.split("/").some(part => !part || /[.\s]$|^\.git$/i.test(part) || DEVICE.test(part))
	) {
		throw new ToolError("Expected a relative fixture path without links, .git, selectors or traversal.");
	}
}

function enabled(parent: ToolSession, name: string): boolean {
	if (parent.toolAllowlist && !parent.toolAllowlist.includes(name)) return false;
	if (parent.getToolSources && !parent.getToolSources()[name]?.startsWith("builtin\0")) return false;
	if (parent.xdev && !parent.xdev.builtInNames.has(name)) return false;
	return (
		parent.getEnabledToolNames?.().includes(name) ??
		(parent.xdev?.mountedNames.has(name) || parent.isToolActive?.(name) === true)
	);
}

// Check the arguments *after* xd:// coercion. In particular, a repaired path or
// flattened array must never bypass the same boundary as a literal path.
function guard(name: string, args: unknown): void {
	if (!isRecord(args)) throw new ToolError("Expected device arguments.");
	for (const key of ["path", "file", "target"]) {
		if (args[key] !== undefined) fixturePath(args[key]);
	}
	for (const list of [args.paths, args.callers]) {
		if (Array.isArray(list)) for (const file of list) fixturePath(file);
	}
	if (Array.isArray(args.ranges)) {
		for (const range of args.ranges) fixturePath(typeof range === "string" && range.replace(/:\d+-\d+$/, ""));
	}
	if (name === "contract" && Object.keys(args).some(key => key !== "path" && key !== "symbols")) {
		throw new ToolError("Probe permits contract reads only (path, symbols).");
	}
	if (name === "verify" && (args.plan !== true || args.baseline)) {
		throw new ToolError("Probe permits verify plans only.");
	}
}

/** Only the fixture's own mounted results can establish visible-line evidence. */
export class ProbeSession {
	readonly messages: ToolResultMessage[] = [];
	readonly #state: XdevState;
	readonly #files = new Set<string>();

	constructor(
		readonly cwd: string,
		private readonly parent: ToolSession,
	) {
		const session: ToolSession = {
			cwd,
			hasUI: false,
			settings: Settings.isolated(),
			enableLsp: false,
			getSessionFile: () => null,
			getSessionSpawns: () => null,
			getContextMessages: () => this.messages,
		};
		const tools = new Map<string, Tool>();
		for (const device of [
			new SliceTool(session),
			new ImpactTool(session),
			new ContextTool(session),
			new ContractTool(session),
			new VerifyTool(session, { offlinePlan: true }),
		]) {
			tools.set(device.name, device);
		}
		this.#state = {
			tools,
			mountedNames: new Set(),
			builtInNames: new Set(tools.keys()),
			isActive: () => false,
			decorateExecution: device => ({
				...device,
				execute: (id, args, signal) => {
					guard(device.name, args);
					return device.execute(id, args, signal);
				},
			}),
		};
	}

	async write(file: string, content: string, signal: AbortSignal): Promise<void> {
		throwIfAborted(signal);
		fixturePath(file);
		const parts = file.split("/");
		let dir = this.cwd;
		for (let i = 0; i < parts.length - 1; i++) {
			throwIfAborted(signal);
			dir = path.join(dir, parts[i]);
			try {
				await fs.mkdir(dir);
			} catch (error) {
				if (!isRecord(error) || error.code !== "EEXIST" || !(await fs.lstat(dir)).isDirectory()) throw error;
			}
		}
		const absolute = path.join(this.cwd, file);
		// Never open an existing inode for writing, even on replacement.
		if (this.#files.has(file)) {
			const stat = await fs.lstat(absolute);
			if (!stat.isFile() || stat.nlink !== 1) throw new ToolError("Not a regular fixture file.");
			await fs.unlink(absolute);
		}
		await fs.writeFile(absolute, content, { flag: "wx", signal });
		this.#files.add(file);
	}

	async call(id: string, tool: string, args: Record<string, unknown>, signal: AbortSignal) {
		const name = stripXdUrlPrefix(tool);
		// A live grant is required even for argument validation and device docs.
		const state = this.#state;
		state.mountedNames.clear();
		if (state.tools.has(name) && enabled(this.parent, name)) state.mountedNames.add(name);
		const payload = name === "verify" ? { plan: true, ...args } : args;
		const { result, xdev } = await dispatchXdevTool(state, name, JSON.stringify(payload), id, signal);
		this.messages.push({
			role: "toolResult",
			toolName: "write",
			toolCallId: id,
			content: result.content,
			details: { xdev },
			isError: result.isError ?? false,
			timestamp: Date.now(),
		});
		return result;
	}
}
