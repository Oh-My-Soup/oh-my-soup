import * as os from "node:os";
import * as path from "node:path";
import type { TSTypeParameterDeclaration } from "@babel/types";
import { countNewlines, pathIsWithin, TempDir, truncate } from "@oh-my-soup/pi-utils";
import { parseCleanseDiagnostics } from "../../cleanse/parsers";
import { quotePosixArgv } from "../../utils/shell-quote";
import { resolveTsrs } from "../../utils/tsrs";
import type { ToolSession } from "../index";
import { throwIfAborted, ToolError } from "../tool-errors";
import type { SourceFile, SourceGraph } from "./graph";
import { importFile, program } from "./symbols";
import { executeCheck } from "./verify";

export interface ContractExport {
	name: string;
	value?: boolean;
	type?: true | TSTypeParameterDeclaration;
}

interface CheckResult {
	failures: string[];
	gaps: string[];
}

/** Value assignment checks overloads and parameter variance. Type-only exports need a constraint,
 * not a namespace-object comparison (which would silently ignore interfaces and aliases). */
function comparisons(contract: SourceFile, selected: ContractExport[]) {
	const lines = [
		'import * as Expected from "./m0";',
		'import * as Actual from "./m1";',
		"type Assignable<E, A extends E> = A;",
	];
	const owner = new Map<number, string>();
	let line = lines.length + 1;
	function add(name: string, text: string) {
		lines.push(text);
		const end = line + countNewlines(text);
		while (line <= end) owner.set(line++, name);
	}
	for (const [index, { name, value, type }] of selected.entries()) {
		if (value) add(name, `const v${index}: typeof Expected.${name} = Actual.${name};`);
		if (!type) continue;
		const params = type === true ? [] : type.params;
		const defs = params.map(p => {
			const constraint = p.constraint && contract.text.slice(p.constraint.start!, p.constraint.end!);
			return constraint ? `${p.name.name} extends ${constraint}` : p.name.name;
		});
		const generic = defs.length ? `<${defs.join(", ")}>` : "";
		const args = params.length ? `<${params.map(p => p.name.name).join(", ")}>` : "";
		add(name, `type T${index}${generic} = Assignable<Expected.${name}${args}, Actual.${name}${args}>;`);
	}
	return { text: lines.join("\n"), owner };
}

/** Stage only graph-admitted snapshots. Flatten paths to generated IDs and remap their static
 * edges so the compiler cannot follow an ignored file, a newly swapped link or a workspace config. */
async function stage(
	dir: TempDir,
	graph: SourceGraph,
	modules: Map<SourceFile, string>,
	signal?: AbortSignal,
): Promise<string | undefined> {
	for (const [file, filename] of modules) {
		throwIfAborted(signal);
		if (modules.size > 128) return "dependency limit (128 modules)";
		const tree = program(file);
		if (!tree) return `cannot parse ${file.path}`;
		if (/\/\/\/\s*<reference\b|@ts-nocheck\b|@jsxImportSource\b|\b(?:import|require)\s*\(/i.test(file.text)) {
			return `unsupported compiler directive or non-static import in ${file.path}`;
		}
		let text = "";
		let offset = 0;
		for (const statement of tree.body) {
			if (
				statement.type !== "ImportDeclaration" &&
				statement.type !== "ExportNamedDeclaration" &&
				statement.type !== "ExportAllDeclaration"
			) {
				continue;
			}
			const { source } = statement;
			if (!source) continue;
			const dep = importFile(graph, file, source.value);
			if (!dep || !/\.(?:[cm]?ts|tsx)$/.test(dep.path)) return `${file.path}: unresolved ${source.value}`;
			let target = modules.get(dep);
			if (!target) {
				target = moduleName(dep, modules.size);
				modules.set(dep, target);
			}
			text += file.text.slice(offset, source.start!) + `"./${target.split(".")[0]}"`;
			offset = source.end!;
		}
		await Bun.write(dir.join(filename), text + file.text.slice(offset));
	}
}

function moduleName(file: SourceFile, index: number): string {
	const extension = file.path.endsWith(".tsx") ? ".tsx" : /\.d\.[cm]?ts$/.test(file.path) ? ".d.ts" : ".ts";
	return `m${index}${extension}`;
}

export async function checkContract(
	session: ToolSession,
	graph: SourceGraph,
	contract: SourceFile,
	actual: SourceFile,
	selected: ContractExport[],
	signal?: AbortSignal,
): Promise<CheckResult> {
	const failures = new Set<string>();
	const gaps: string[] = [];
	if (session.getToolForEvalBridge?.("bash")?.name !== "bash") {
		throw new ToolError("Contract checks require bash enabled in this session.");
	}
	const checker = resolveTsrs(session.cwd);
	if (!checker) return { failures: [], gaps: ["tsrs is not installed"] };
	if (pathIsWithin(session.cwd, os.tmpdir())) {
		throw new ToolError("Contract checks need a temporary directory outside the workspace.");
	}
	await using dir = await TempDir.create("@oms-contract-");
	const modules = new Map([
		[contract, moduleName(contract, 0)],
		[actual, moduleName(actual, 1)],
	] as const);
	const gap = await stage(dir, graph, modules, signal);
	if (gap) return { failures: [], gaps: [gap] };
	const { text, owner } = comparisons(contract, selected);
	const config = {
		compilerOptions: {
			strict: true,
			noEmit: true,
			noResolve: true,
			skipLibCheck: false,
			module: "ESNext",
			moduleResolution: "Bundler",
			moduleDetection: "force",
			target: "ES2024",
			jsx: "preserve",
			types: [],
			typeRoots: [],
		},
		files: ["check.ts", ...modules.values()],
	};
	await Bun.write(dir.join("check.ts"), text);
	await Bun.write(dir.join("tsconfig.json"), JSON.stringify(config));
	const command = quotePosixArgv([
		checker.split(path.sep).join("/"),
		"-p",
		dir.join("tsconfig.json").split(path.sep).join("/"),
		"--pretty",
		"false",
	]);
	const { output, details, failed } = await executeCheck(session, { command, cwd: ".", kind: "check" }, 30, signal);
	if (details.timedOut) return { failures: [], gaps: ["checker timed out"] };
	if (details.meta?.truncation || details.meta?.minimized || details.spotlight?.savedTokens) {
		gaps.push("checker output shortened");
	}
	const diagnostics = parseCleanseDiagnostics("generic", {
		checker,
		projectCwd: dir.absolute(),
		checkerCwd: session.cwd,
		stdout: output,
		stderr: "",
	});
	const sources = new Map<string, string>();
	if (diagnostics.length) {
		for (const [file, filename] of modules) sources.set(filename, file.path);
	}
	for (const { file, line, code, message } of diagnostics) {
		const name = file === "check.ts" && line ? owner.get(line) : undefined;
		if (name && /^(?:TS2339|TS2551|TS2694|TS2724|TS1362)$/.test(code ?? "")) {
			failures.add(`Missing: ${name}`);
		} else if (name && /^(?:TS2322|TS2344|TS2314|TS2315|TS2707|TS2739|TS2741)$/.test(code ?? "")) {
			failures.add(`Incompatible: ${name} — ${truncate(message, 190)}`);
		} else {
			const source = (file && sources.get(file)) ?? name ?? file;
			gaps.push(`${source}:${line} ${code} ${truncate(message, 150)}`);
		}
	}
	if (!diagnostics.length && (failed || details.exitCode)) {
		gaps.push(`checker failed: ${truncate(output.trim(), 200)}`);
	}
	return { failures: [...failures], gaps };
}
