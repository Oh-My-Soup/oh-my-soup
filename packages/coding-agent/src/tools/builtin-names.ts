import type { AgentTool } from "@oh-my-soup/pi-agent-core";

export const BUILTIN_TOOL_NAMES = [
	"read",
	"bash",
	"edit",
	"ast_grep",
	"ast_edit",
	"ask",
	"beads",
	"board",
	"debug",
	"disasm",
	"objdump",
	"ida",
	"eval",
	"frida",
	"github",
	"gitlab",
	"glob",
	"gpu",
	"gpu_kernel",
	"grep",
	"find",
	"slice",
	"impact",
	"verify",
	"context",
	"contract",
	"probe",
	"digest",
	"survey",
	"changes",
	"bench",
	"environment",
	"lsp",
	"checkpoint",
	"rewind",
	"context_notes",
	"new_context",
	"security_scan",
	"ssh",
	"task",
	"wait",
	"todo",
	"notes",
	"web_search",
	"write",
	"memory_edit",
	"retain",
	"recall",
	"reflect",
	"learn",
	"manage_skill",
] as const;

export type BuiltinToolName = (typeof BUILTIN_TOOL_NAMES)[number];

/** CLI help entry: summary and whether default settings activate the tool (`detected`: only when `detectedWhen` holds). */
export type BuiltinToolHelp =
	| { summary: string; defaultState: "on" | "off" }
	| { summary: string; defaultState: "detected"; detectedWhen: string };

/** Keyed by name so no tool ships without help; entry order is CLI help order (most-used first). */
export const BUILTIN_TOOL_HELP: Record<BuiltinToolName, BuiltinToolHelp> = {
	read: { summary: "Read files, directories, URLs, archives, and databases", defaultState: "on" },
	edit: { summary: "Edit files in place", defaultState: "on" },
	write: { summary: "Create or overwrite files", defaultState: "on" },
	bash: { summary: "Execute shell commands", defaultState: "on" },
	grep: { summary: "Search file contents by regex", defaultState: "on" },
	glob: { summary: "Find files by glob pattern", defaultState: "on" },
	find: {
		summary: "Find code by describing what it does",
		defaultState: "detected",
		detectedWhen: "a native judge model is available",
	},
	slice: { summary: "Read a symbol with its dependencies", defaultState: "on" },
	impact: { summary: "Find references, downstream consumers, and affected tests", defaultState: "on" },
	verify: { summary: "Run checks targeted to changed code", defaultState: "on" },
	context: { summary: "Refresh code context without repeating visible lines", defaultState: "on" },
	contract: { summary: "Read shared TypeScript contracts or check implementations", defaultState: "on" },
	probe: { summary: "Replay tool calls in a disposable workspace and check token budgets", defaultState: "on" },
	digest: { summary: "Summarize, compare, and expand groups of output lines", defaultState: "on" },
	survey: { summary: "Map the structure of a codebase", defaultState: "on" },
	changes: { summary: "Inspect workspace changes and verification evidence", defaultState: "on" },
	bench: { summary: "Benchmark commands and compare results", defaultState: "on" },
	environment: { summary: "Inspect toolchains and prepare reusable command environments", defaultState: "on" },
	eval: { summary: "Run Python/JS cells with browser, computer, and binary-analysis helpers", defaultState: "on" },
	gpu: { summary: "Compute vector and matrix operations on GPU or CPU", defaultState: "on" },
	task: { summary: "Launch subagents for parallel work", defaultState: "on" },
	wait: { summary: "Wait for background jobs", defaultState: "on" },
	todo: { summary: "Track a todo list", defaultState: "on" },
	notes: { summary: "Save session reference notes across compaction and resume", defaultState: "on" },
	beads: { summary: "Track durable work in the native dependency-aware Beads graph", defaultState: "on" },
	board: { summary: "Share findings, questions, and file ownership across directory boards", defaultState: "on" },
	ask: { summary: "Ask the user questions (interactive mode only)", defaultState: "on" },
	web_search: { summary: "Search the web", defaultState: "on" },
	lsp: { summary: "Language server queries (code intelligence)", defaultState: "on" },
	ast_edit: { summary: "Rewrite code with AST patterns", defaultState: "on" },
	debug: { summary: "Debug a running process over DAP", defaultState: "on" },
	ida: {
		summary: "Open, edit, and script IDA Pro databases",
		defaultState: "detected",
		detectedWhen: "IDA Pro is installed",
	},
	disasm: {
		summary: "Open binaries and query IDA, Ghidra, or Binary Ninja",
		defaultState: "on",
	},
	objdump: {
		summary: "Inspect binary headers, sections, symbols, instructions, and bytes with LLVM objdump",
		defaultState: "detected",
		detectedWhen: "LLVM objdump is available",
	},
	frida: { summary: "Instrument live processes with Frida", defaultState: "on" },
	ssh: {
		summary: "Manage SSH sessions for remote commands and files",
		defaultState: "detected",
		detectedWhen: "the ssh client is available",
	},
	ast_grep: { summary: "Search code with AST patterns", defaultState: "off" },
	github: { summary: "Query and act on GitHub repositories, issues, and PRs", defaultState: "off" },
	gitlab: { summary: "Query and act on GitLab projects, issues, MRs, and CI pipelines", defaultState: "off" },
	gpu_kernel: { summary: "Evaluate custom numeric expressions on GPU or CPU", defaultState: "off" },
	checkpoint: { summary: "Mark a conversation checkpoint before exploratory work", defaultState: "off" },
	rewind: { summary: "Rewind to a saved checkpoint", defaultState: "off" },
	context_notes: { summary: "Read or replace the session's persistent context notes", defaultState: "off" },
	new_context: { summary: "Request a fresh context window after the current turn", defaultState: "off" },
	retain: { summary: "Store facts in long-term memory", defaultState: "off" },
	recall: { summary: "Search long-term memory", defaultState: "off" },
	reflect: { summary: "Synthesize an answer from long-term memory", defaultState: "off" },
	memory_edit: { summary: "Edit or forget long-term memories", defaultState: "off" },
	learn: { summary: "Capture reusable lessons in long-term memory", defaultState: "off" },
	manage_skill: { summary: "Create, update, or delete managed skills", defaultState: "off" },
	security_scan: { summary: "Run security scans", defaultState: "off" },
};

export const HIDDEN_TOOL_NAMES = ["yield", "goal", "think", "video_read"] as const;

export type HiddenToolName = (typeof HIDDEN_TOOL_NAMES)[number];

const CANONICAL_TOOL_NAMES: ReadonlySet<string> = new Set([...BUILTIN_TOOL_NAMES, ...HIDDEN_TOOL_NAMES]);

/** Canonicalize built-in IDs and legacy aliases. Leave plugin names unchanged. */
export function normalizeToolName(name: string): string {
	const lower = name.toLowerCase();
	if (lower === "search") return "grep";
	return CANONICAL_TOOL_NAMES.has(lower) ? lower : name;
}

/** Lowercased Claude Code tool names with an oms equivalent; Claude-only tools (`ExitPlanMode`, `KillShell`) have none. */
const CLAUDE_CODE_TOOL_NAMES: ReadonlyMap<string, BuiltinToolName> = new Map([
	["task", "task"],
	["agent", "task"],
	["bash", "bash"],
	["read", "read"],
	["notebookread", "read"],
	["ls", "read"],
	["webfetch", "read"],
	["skill", "read"],
	["write", "write"],
	["edit", "edit"],
	["multiedit", "edit"],
	["notebookedit", "edit"],
	["glob", "glob"],
	["grep", "grep"],
	["websearch", "web_search"],
	["todowrite", "todo"],
	["todoread", "todo"],
	["askuserquestion", "ask"],
]);

/** Canonicalize a tool name written in the Claude Code dialect, falling back to {@link normalizeToolName}. */
export function normalizeClaudeCodeToolName(name: string): string {
	return CLAUDE_CODE_TOOL_NAMES.get(name.toLowerCase()) ?? normalizeToolName(name);
}

/** Normalize and deduplicate tool names while preserving first-seen order. */
export function normalizeToolNames(names: Iterable<string>): string[] {
	return [...new Set(Array.from(names, normalizeToolName))];
}

/**
 * Presentation order of an enabled tool set: built-ins keep their given order, then every other tool
 * sorted by name, so tool arrival order (MCP connects, extension registration) cannot change the
 * cached request prefix between launches (issue #20327).
 */
export function presentationOrder(names: readonly string[], builtIns: ReadonlySet<string>): string[] {
	const others = names.filter(name => !builtIns.has(name)).sort();
	return [...names.filter(name => builtIns.has(name)), ...others];
}

/** The name the model calls tool `name` by (its custom wire name when it declares one), for prompts that reference it. */
export function toolWireName(registry: ReadonlyMap<string, AgentTool>, name: string): string {
	const tool = registry.get(name);
	return typeof tool?.customWireName === "string" ? tool.customWireName : name;
}

/** MCP tool names carry the `mcp__<server>_<tool>` prefix minted by `createMCPToolName`. */
export function isMCPToolName(name: string): boolean {
	return name.startsWith("mcp__");
}
