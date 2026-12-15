import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { Node, Statement } from "@babel/types";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { isRecord, sanitizeText, truncate } from "@oh-my-soup/pi-utils";
import { normalizeToLF } from "../../edit/normalize";
import { sessionLocalProtocolOptions } from "../../internal-urls/context";
import { resolveLocalRoot, resolveLocalUrlToPath } from "../../internal-urls/local-protocol";
import contractDescription from "../../prompts/tools/contract.md" with { type: "text" };
import { approvalRestrictions, restrictedFolderReason } from "../approval";
import { approvalCacheKeyForPath, approvalDirectoryKey } from "../approval-cache";
import { approvalTreeSearchKey } from "../approval-targets";
import type { ToolSession } from "../index";
import { eligibleFile } from "../jfind/tree";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { checkContract, type ContractExport } from "./contract-check";
import { type SourceFile, type SourceGraph, sourceGraph } from "./graph";
import { bindings, program, scriptUses } from "./symbols";

const contractSchema = type({
	path: "string",
	"symbols?": "string[]",
	"implementation?": "string",
	"revision?": "string",
});

function workspaceFile(graph: SourceGraph, input: string): SourceFile {
	const relative = input.replaceAll("\\", "/");
	const file = graph.files.get(path.posix.normalize(relative));
	if (!file || !/\.(?:[cm]?ts|tsx)$/.test(relative) || relative.split("/").includes("..")) {
		throw new ToolError(`Not an indexed workspace TypeScript file: ${input}`);
	}
	return file;
}

async function localFile(session: ToolSession, url: string): Promise<SourceFile> {
	const options = sessionLocalProtocolOptions(session);
	if (!options.getArtifactsDir?.() && !options.getSessionId?.()) throw new ToolError("No local:// session.");
	const root = resolveLocalRoot(options);
	const file = resolveLocalUrlToPath(url, options);
	const relative = path.relative(root, file);
	const stat = await fs.lstat(file);
	if (
		!stat.isFile() ||
		stat.size > 1024 * 1024 ||
		!eligibleFile(relative.split(path.sep).join("/"), stat.size, false) ||
		!/\.(?:[cm]?ts|tsx)$/.test(relative) ||
		/[\0\r\n:]/.test(relative) ||
		/[?#]/.test(url) ||
		(await fs.lstat(root)).isSymbolicLink() ||
		path.relative(await fs.realpath(root), await fs.realpath(file)) !== relative
	) {
		throw new ToolError(`Expected a regular local:// TypeScript file up to 1 MiB, without links: ${url}`);
	}
	const { O_RDONLY, O_NOFOLLOW, O_NONBLOCK } = fs.constants;
	const handle = await fs.open(file, O_RDONLY | (O_NOFOLLOW ?? 0) | (O_NONBLOCK ?? 0));
	try {
		const opened = await handle.stat();
		if (stat.ino !== opened.ino || stat.dev !== opened.dev || stat.size !== opened.size || !opened.isFile()) {
			throw new ToolError(`Local file changed while opening: ${url}`);
		}
		const text = normalizeToLF(new TextDecoder("utf-8", { fatal: true }).decode(await handle.readFile()));
		return { path: url, text, imports: [], test: false };
	} finally {
		await handle.close();
	}
}

interface Part {
	statement: Statement;
	node: Node;
}

/** Index exact AST spans: overloads and multiple declarations on one line are common in handoffs. */
function select(file: SourceFile, symbols: string[] | undefined, checking: boolean) {
	const tree = program(file);
	if (!tree) throw new ToolError(`Cannot parse TypeScript contract: ${file.path}`);
	const { exports, stars } = bindings(file);
	const names = new Set(symbols ?? exports.keys());
	const gaps: string[] = [];
	if (!symbols && stars.length) gaps.push("export * cannot define a single-file contract");
	if (!names.size) throw new ToolError("Select at least one explicit export from the contract.");
	const parts = new Map<string, Part[]>();
	function add(name: string, statement: Statement, node: Node) {
		const group = parts.get(name);
		if (group) group.push({ statement, node });
		else parts.set(name, [{ statement, node }]);
	}
	for (const statement of tree.body) {
		if (statement.type === "ImportDeclaration") {
			for (const spec of statement.specifiers) add(spec.local.name, statement, statement);
			continue;
		}
		const named = statement.type === "ExportNamedDeclaration";
		const primary = statement.type === "ExportDefaultDeclaration";
		const node = named || primary ? statement.declaration : statement;
		if (!node) continue;
		if (node.type === "VariableDeclaration") {
			for (const item of node.declarations) if (item.id.type === "Identifier") add(item.id.name, statement, item);
		} else if ("id" in node && node.id?.type === "Identifier") add(node.id.name, statement, node);
		else if (primary && node.type !== "Identifier") add("default", statement, node);
		if (named && node.type === "TSModuleDeclaration" && !symbols) gaps.push("namespace export");
	}
	const selected: ContractExport[] = [];
	const needed = new Set<string>();
	const aliases: string[] = [];
	for (const name of names) {
		const entry = exports.get(name);
		const group = entry && !entry.source ? parts.get(entry.name) : undefined;
		if (!entry || !group || !/^[$_\p{ID_Start}][$\p{ID_Continue}]*$/u.test(name)) {
			gaps.push(`no local export: ${name}`);
			continue;
		}
		if (!checking) {
			needed.add(entry.name);
			if (entry.name !== name && !group.some(p => p.statement.type === "ExportDefaultDeclaration")) {
				aliases.push(`export { ${entry.name} as ${name} };`);
			}
			continue;
		}
		const shape: ContractExport = { name };
		for (const { node } of group) {
			if (node.type === "ImportDeclaration") continue;
			if (node.type !== "TSInterfaceDeclaration" && node.type !== "TSTypeAliasDeclaration") shape.value = true;
			if (node.type === "TSEnumDeclaration") shape.type = true;
			if (
				node.type === "TSInterfaceDeclaration" ||
				node.type === "TSTypeAliasDeclaration" ||
				node.type === "ClassDeclaration"
			) {
				shape.type = node.typeParameters?.type === "TSTypeParameterDeclaration" ? node.typeParameters : true;
			}
		}
		if (shape.type || shape.value) selected.push(shape);
		else gaps.push(`external export: ${name}`);
	}
	if (checking) return { declarations: [], selected, gaps };

	const excerpts = new Map<number, string>();
	for (const local of needed) {
		for (const { statement, node } of parts.get(local)!) {
			const variable = node.type === "VariableDeclarator";
			const start = variable ? node.start! : statement.start!;
			if (excerpts.has(start)) continue;
			const fn = variable ? node.init : node;
			const body =
				fn?.type === "FunctionDeclaration" ||
				fn?.type === "FunctionExpression" ||
				fn?.type === "ArrowFunctionExpression"
					? fn.body
					: undefined;
			const end = body?.start ?? (variable ? node.end! : statement.end!);
			let prefix = "";
			if (variable) {
				const declaration = statement.type === "ExportNamedDeclaration" ? statement.declaration : statement;
				if (declaration?.type === "VariableDeclaration") {
					prefix = file.text.slice(statement.start!, declaration.declarations[0].start!);
				}
			}
			excerpts.set(start, prefix + file.text.slice(start, end).trimEnd() + (body ? " { … }" : variable ? ";" : ""));
			if (node.type === "ImportDeclaration") gaps.push(`external type: ${local}`);
			scriptUses(node, (name, use) => {
				if (use.start! < end && parts.has(name)) needed.add(name);
			});
		}
	}
	const declarations = [...excerpts.keys()].sort((a, b) => a - b).map(offset => excerpts.get(offset)!);
	return { declarations: declarations.concat(aliases), selected, gaps };
}

export class ContractTool implements AgentTool<typeof contractSchema> {
	readonly name = "contract";
	readonly label = "Contract";
	readonly loadMode = "discoverable";
	readonly summary = "Read shared TypeScript exports by revision or check an implementation against them";
	readonly description = contractDescription.trim();
	readonly parameters = contractSchema;
	readonly strict = true;
	readonly approval = (args: unknown): "read" | "exec" =>
		isRecord(args) && args.implementation === undefined ? "read" : "exec";
	readonly approvalCacheTargets = (args: unknown): string[] => {
		const keys: string[] = [];
		if (isRecord(args) && typeof args.path === "string" && args.path.startsWith("local://")) {
			keys.push(
				approvalCacheKeyForPath(resolveLocalUrlToPath(args.path, sessionLocalProtocolOptions(this.session))),
			);
		}
		if (!keys.length || this.approval(args) === "exec") {
			keys.push(approvalTreeSearchKey(approvalDirectoryKey(this.session.cwd)));
		}
		return keys;
	};

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: typeof contractSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		const { session } = this;
		const { path: address, implementation, revision, symbols } = params;
		if (implementation !== undefined && session.getPlanModeState?.()?.enabled) {
			throw new ToolError("Plan mode permits contract reads only; omit implementation.");
		}
		const denied = restrictedFolderReason(this, params, approvalRestrictions(session.settings, session.cwd));
		if (denied) throw new ToolError(denied);
		const local = address.startsWith("local://");
		const graph = local ? undefined : await sourceGraph(session, signal);
		const file = graph ? workspaceFile(graph, address) : await localFile(session, address);
		throwIfAborted(signal);
		const digest = new Bun.CryptoHasher("sha256").update(file.text).digest("hex").slice(0, 24);
		const lines = [`${address} revision ${digest}`];
		if (revision !== undefined && revision !== digest) {
			return toolResult().text(`${lines[0]}\nSTALE: reread without revision.`).error(true).done();
		}
		const { declarations, selected, gaps } = select(file, symbols, implementation !== undefined);
		let failed = false;
		if (implementation === undefined) lines.push(...declarations);
		else if (selected.length) {
			const workspace = graph ?? (await sourceGraph(session, signal));
			const actual = workspaceFile(workspace, implementation);
			if (actual === file) throw new ToolError("Implementation must differ from the contract.");
			const result = await checkContract(session, workspace, file, actual, selected, signal);
			failed = result.failures.length > 0;
			lines.push(...result.failures);
			gaps.push(...result.gaps);
			if (!failed && !gaps.length) lines.push(`Compatible: ${implementation} (${selected.length} exports)`);
		}
		if (gaps.length) {
			lines.push(`Incomplete: ${gaps.slice(0, 6).join("; ")}${gaps.length > 6 ? `; +${gaps.length - 6}` : ""}`);
		}
		const text = sanitizeText(lines.join("\n"));
		const limit = implementation === undefined ? 16000 : 4000;
		return toolResult()
			.text(truncate(text, limit, "\nIncomplete: narrow symbols."))
			.error(failed || gaps.length > 0 || text.length > limit)
			.done();
	}
}
