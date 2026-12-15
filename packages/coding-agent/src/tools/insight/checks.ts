import * as path from "node:path";
import * as vcs from "@oh-my-soup/pi-natives/vcs";
import { $which, isRecord, pathIsWithin } from "@oh-my-soup/pi-utils";
import { parseWorkDirDirtyPaths } from "../../autoresearch/git";
import type { CleanseParserKind } from "../../cleanse/parsers";
import { quotePosixArgument } from "../../utils/shell-quote";
import { resolveTsrs } from "../../utils/tsrs";
import type { ToolSession } from "../index";
import { renderError, throwIfAborted, ToolError } from "../tool-errors";
import { crateGates, fileGates, type GateKind, type Recipe, typeScriptGate } from "./gate";
import { affected, type SourceGraph } from "./graph";
import { resolveTarget } from "./symbols";

export interface Check {
	cwd: string;
	command: string;
	kind: GateKind | "check" | "explicit";
	parser?: CleanseParserKind;
}

interface CheckPlan {
	roots: string[];
	checks: Check[];
	gaps: string[];
	missing?: boolean;
}

interface Selection {
	target?: string;
	file?: string;
	paths?: string[];
	commands?: string[];
	gate?: boolean;
}

const MAX_CHECKS = 8;
const MAX_GATE_CHECKS = 16;
const MAX_COMMAND = 2_048;
const MAX_FILES = 32;
const DEPTH = 8;

async function changedPaths(cwd: string, signal?: AbortSignal): Promise<string[]> {
	try {
		const repo = vcs.repo(cwd);
		if (!repo) throw new ToolError("No repository; specify target, paths or commands.");
		const status = await repo.statusPorcelain({ untracked: "all", nulTerminated: true }, signal);
		return parseWorkDirDirtyPaths(status, repo.prefixOf(cwd) ?? "");
	} catch (error) {
		throwIfAborted(signal);
		if (error instanceof ToolError) throw error;
		throw new ToolError(`Cannot determine changed paths: ${renderError(error)}. Specify paths instead.`);
	}
}

function nearest(graph: SourceGraph, file: string, name: string): string | undefined {
	let dir = path.posix.dirname(file);
	for (;;) {
		const candidate = path.posix.join(dir, name);
		if (graph.files.has(candidate)) return candidate;
		if (dir === "." || dir === "/") return undefined;
		dir = path.posix.dirname(dir);
	}
}

function argument(value: string): string {
	return /^[\w./@+-]+$/.test(value) ? value : quotePosixArgument(value);
}

/** Local runners are preferred, but never ask a package manager to download one. */
function runner(cwd: string, root: string, name: string, python = false): string | undefined {
	const directory = path.resolve(cwd, root);
	const bin = python ? `.venv/${process.platform === "win32" ? "Scripts" : "bin"}` : "node_modules/.bin";
	const local = $which(name, {
		cwd: directory,
		PATH: [path.join(directory, bin), path.join(cwd, bin)].join(path.delimiter),
	});
	if (local) return argument(local.replaceAll("\\", "/"));
	return $which(name) ? name : undefined;
}

interface Package {
	manager: string;
	test: string;
	rustTest?: boolean;
	check?: string;
	typeScript?: string;
}

function readPackage(text: string): Package {
	const pkg: unknown = JSON.parse(text);
	if (!isRecord(pkg)) throw new ToolError("Invalid package.json");
	const scripts = isRecord(pkg.scripts) ? pkg.scripts : {};
	const manager = typeof pkg.packageManager === "string" ? pkg.packageManager.split("@")[0] : "";
	const check = ["check:types", "typecheck", "type-check", "check"].find(name => typeof scripts[name] === "string");
	return {
		manager: /^(?:bun|npm|pnpm|yarn)$/.test(manager) ? manager : "",
		test: typeof scripts.test === "string" ? scripts.test : "",
		rustTest: typeof scripts["test:rs"] === "string" && !!scripts["test:rs"].trim(),
		check,
		typeScript: check ? String(scripts[check]) : undefined,
	};
}

/** Select file consumers, never a repository-wide test fallback. */
export async function planChecks(
	session: ToolSession,
	graph: SourceGraph,
	selection: Selection,
	signal?: AbortSignal,
	offlinePlan = false,
): Promise<CheckPlan> {
	const { cwd } = session;
	const { target, file, paths, commands, gate } = selection;
	if (gate && commands) throw new ToolError("Use gate:true or explicit commands, not both.");
	if (offlinePlan && !target && !file && !paths && !commands) {
		throw new ToolError("Offline planning requires target, paths or commands.");
	}
	if (paths && (target || file)) throw new ToolError("Use target or paths, not both.");
	if (paths?.length === 0) throw new ToolError("Provide at least one path.");
	if (
		commands &&
		(!commands.length || commands.length > MAX_CHECKS || commands.some(c => !c.trim() || c.length > MAX_COMMAND))
	) {
		throw new ToolError(`Provide 1–${MAX_CHECKS} nonempty commands of at most ${MAX_COMMAND} characters each.`);
	}
	const subject = target ?? file;
	if (subject !== undefined && !subject.trim()) throw new ToolError("Specify a nonempty target.");
	const selected = subject
		? [resolveTarget(graph, subject, file).file.path]
		: (paths ?? (commands ? [] : await changedPaths(cwd, signal)));
	throwIfAborted(signal);
	const gaps = new Set<string>(gate ? [] : graph.gaps);
	if (offlinePlan) gaps.add("Offline plan: installed runners not inspected");
	const roots: string[] = [];
	for (const name of selected) {
		const relative = path.relative(cwd, path.resolve(cwd, name)).split(path.sep).join("/");
		if (graph.files.has(relative)) roots.push(relative);
		else gaps.add(`Not indexed or deleted: ${name}`);
	}
	if (commands) {
		return { roots, checks: commands.map(command => ({ command, cwd: ".", kind: "explicit" })), gaps: [...gaps] };
	}
	if (!selected.length) gaps.add("No changed files in the working directory");
	const affectedFiles = affected(graph, roots.sort(), DEPTH);
	const checks = new Map<string, Check>();
	const packages = new Map<string, Package>();
	const configs = new Set<string>();
	const crates = new Set<string>();
	const maxChecks = gate ? MAX_GATE_CHECKS : MAX_CHECKS;
	const selectedFiles = new Set<string>();
	const testFiles = new Set<string>();
	const recipes = new Map<string, Recipe[]>();
	const typedPackages = new Set<string>();

	function lookup(root: string, name: string, python = false): string | undefined {
		if (offlinePlan) return;
		if (name === "bun" || name === "node" || name.startsWith("cargo")) return $which(name) ? name : undefined;
		return runner(cwd, root, name, python);
	}

	function add(
		kind: Check["kind"],
		root: string,
		command: string,
		filePath?: string,
		parser?: CleanseParserKind,
	): void {
		const key = `${root}\0${command}`;
		const existing = checks.get(key);
		if (!existing && checks.size === maxChecks) {
			gaps.add(`Check limit ${maxChecks} reached; narrow paths`);
			return;
		}
		let line = existing?.command ?? command;
		if (filePath) {
			if (!selectedFiles.has(filePath) && selectedFiles.size >= MAX_FILES) {
				gaps.add(`File limit ${MAX_FILES} reached; narrow paths`);
				return;
			}
			const local = path.posix.relative(root, filePath);
			// Keep arguments literal even for runners that interpret globs, options or node IDs.
			if (
				!local ||
				local.startsWith("../") ||
				/[\p{Cc}\\:*?[\]{}]/u.test(local) ||
				!pathIsWithin(cwd, path.resolve(cwd, filePath))
			) {
				gaps.add(`Unsafe or ambiguous runner path skipped: ${filePath}`);
				return;
			}
			line += ` ${argument(`./${local}`)}`;
		}
		if (line.length > MAX_COMMAND) {
			gaps.add(`Command limit ${MAX_COMMAND} reached; narrow paths`);
			return;
		}
		if (filePath) {
			selectedFiles.add(filePath);
			if (kind === "test") testFiles.add(filePath);
		}
		checks.set(key, { kind, cwd: root, command: line, parser });
	}

	function addFileGates(root: string, manifest: string | undefined, name: string, python: boolean): void {
		const key = `${python ? "Python" : "JS/TS"} [${root}]`;
		let tools = recipes.get(key);
		if (!tools) {
			const text = manifest ? graph.files.get(manifest)!.text : "";
			tools = fileGates(python, text, tool => lookup(root, tool, python));
			recipes.set(key, tools);
		}
		for (const { kind, command, parser } of tools) {
			if (command) add(kind, root, command, name, parser);
			else gaps.add(`${key} missing ${kind}`);
		}
	}

	function packageAt(manifest: string): Package {
		let pkg = packages.get(manifest);
		if (!pkg) {
			try {
				pkg = readPackage(graph.files.get(manifest)!.text);
			} catch {
				gaps.add(`Cannot parse ${manifest}`);
				pkg = { manager: "", test: "" };
			}
			packages.set(manifest, pkg);
		}
		return pkg;
	}

	for (const [name, distance] of affectedFiles) {
		throwIfAborted(signal);
		const source = graph.files.get(name);
		if (!source) continue;
		if (distance === DEPTH && graph.consumers.get(name)?.some(next => !affectedFiles.has(next))) {
			gaps.add(`Consumer search limited to ${DEPTH} edges`);
		}
		if (distance && !source.test && !gate) continue;
		if (/\.(?:[cm]?[jt]sx?|json)$/.test(name)) {
			const manifest = nearest(graph, name, "package.json");
			const root = manifest ? path.posix.dirname(manifest) : ".";
			const pkg = manifest ? packageAt(manifest) : undefined;
			const config = nearest(graph, name, "tsconfig.json");
			if (gate) {
				if (!distance) addFileGates(root, manifest, name, false);
				if (pkg?.typeScript && !typedPackages.has(root)) {
					const command = typeScriptGate(pkg.typeScript, tool => lookup(root, tool));
					if (command) {
						add("types", root, command);
						typedPackages.add(root);
					}
				}
				if (!typedPackages.has(root)) {
					if (config) configs.add(config);
					else if (!distance) {
						const tsc = !name.endsWith(".json") && lookup(root, "tsc");
						if (tsc) add("types", root, `${tsc} --noEmit --allowJs --checkJs --pretty false`, name);
						else gaps.add(`JS/TS [${root}] missing types`);
					}
				}
			} else if (config && !pkg?.check) configs.add(config);
			if (!source.test) continue;
			const script = pkg?.test ?? "";
			const framework =
				/\b(vitest|jest)\b/.exec(script)?.[1] ?? /["'](vitest|jest)(?:\/|["'])/.exec(source.text)?.[1];
			if (framework) {
				const bin = lookup(root, framework);
				if (bin) add("test", root, `${bin} ${framework === "jest" ? "--runTestsByPath" : "run"}`, name);
				else gaps.add(`${framework} unavailable in ${root}`);
			} else if (source.text.includes("node:test") || /node\s+--test/.test(script)) {
				if (!gate || lookup(root, "node")) add("test", root, "node --test", name);
				else gaps.add(`node unavailable in ${root}`);
			} else if (!gate || lookup(root, "bun")) {
				add("test", root, gate ? "bun test --no-install" : "bun test", name);
			} else {
				gaps.add(`bun unavailable in ${root}`);
			}
		} else if (name.endsWith(".rs") || path.posix.basename(name) === "Cargo.toml") {
			const manifest = nearest(graph, name, "Cargo.toml");
			if (manifest) crates.add(manifest);
			else gaps.add(`No Cargo package for ${name}`);
		} else if (name.endsWith(".py") || (gate && name.endsWith(".pyi"))) {
			const manifest = nearest(graph, name, "pyproject.toml");
			const root = path.posix.dirname(manifest ?? ".");
			if (source.test) {
				const pytest = lookup(root, "pytest", true);
				if (pytest) add("test", root, `${pytest} -q`, name);
				else gaps.add(`pytest unavailable in ${root}`);
			}
			if (gate && !distance) addFileGates(root, manifest, name, true);
			else if (!distance) {
				const ruff = lookup(root, "ruff", true);
				if (ruff) add("check", root, `${ruff} check --output-format=json`, name);
				else gaps.add(`ruff unavailable in ${root}`);
			}
		} else gaps.add(`No check discovery for ${name}`);
	}
	// Looking up the workspace runner must not schedule its repository-wide check.
	const workspaceSelected = packages.has("package.json");
	const workspace = !gate && graph.files.has("package.json") ? packageAt("package.json") : undefined;
	for (const manifest of crates) {
		const root = path.posix.dirname(manifest);
		let cargo: unknown;
		try {
			cargo = Bun.TOML.parse(graph.files.get(manifest)!.text);
		} catch {
			gaps.add(`Cannot parse ${manifest}`);
			continue;
		}
		const name = isRecord(cargo) && isRecord(cargo.package) ? cargo.package.name : undefined;
		if (typeof name !== "string" || !/^[\w][\w-]*$/.test(name)) {
			gaps.add(`No scoped package in ${manifest}`);
			continue;
		}
		if (gate) {
			for (const { kind, command } of crateGates(name, tool => lookup(root, tool))) {
				if (command) add(kind, root, command);
				else gaps.add(`Rust [${root}] missing ${kind}`);
			}
			continue;
		}
		if (workspace?.rustTest) add("test", ".", `bun run test:rs -- --package ${name}`);
		else add("test", root, "cargo test --quiet");
		add("check", root, "cargo check --quiet --message-format=short");
	}
	for (const [manifest, pkg] of packages) {
		if (gate || (manifest === "package.json" && !workspaceSelected)) continue;
		if (!pkg.check) continue;
		add("check", path.posix.dirname(manifest), `${pkg.manager || workspace?.manager || "bun"} run ${pkg.check}`);
	}
	for (const config of configs) {
		const root = path.posix.dirname(config);
		const executable = offlinePlan ? undefined : resolveTsrs(path.resolve(cwd, root));
		const checker = executable ? argument(executable.replaceAll("\\", "/")) : lookup(root, "tsc");
		if (checker) add(gate ? "types" : "check", root, `${checker} --noEmit --pretty false`);
		else gaps.add(`No installed type checker for ${config}`);
	}
	const planned = [...checks.values()];
	if (gate) {
		// A test in another package counts only for the sources it actually consumes.
		for (const file of testFiles) {
			for (const dependency of graph.files.get(file)!.imports) {
				if (affectedFiles.has(dependency)) testFiles.add(dependency);
			}
		}
		for (const file of roots) {
			if (!testFiles.has(file) && !file.endsWith(".rs") && path.posix.basename(file) !== "Cargo.toml") {
				gaps.add(`No affected tests for ${file}`);
			}
		}
		return { roots, checks: planned, missing: gaps.size > 0, gaps: [...gaps, ...graph.gaps] };
	}
	if (!planned.some(check => check.kind === "test")) gaps.add("No affected tests discovered");
	if (!planned.some(check => check.kind === "check")) gaps.add("No project check discovered");
	return { roots, checks: planned, gaps: [...gaps] };
}
