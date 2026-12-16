import * as path from "node:path";
import { isRecord } from "@oh-my-soup/pi-utils";
import { lexShellCommand } from "../shell-tokenize";
import { completedOutput, hasExecutedTests } from "./test-outcome";

interface RewardCommand {
	kind: "test" | "build" | "typecheck" | "diagnostics";
	cwd: string;
	selection: string;
	tests?: readonly string[];
	paths?: readonly string[];
	packages?: readonly string[];
	languages?: readonly string[];
}

interface Runner {
	kind: RewardCommand["kind"];
	name: string;
	args: string[];
	directory?: string;
}

const PYTHON = /^(?:pytest|unittest|mypy|pyright|basedpyright|ruff|flake8)$/;

// The shell executes the original string. Only recognize a single literal invocation;
// don't infer which side of a pipeline, expansion or fallback supplied its output/status.
const NON_CHECK =
	/^(?:-[hvw]|--(?:help|version|dry(?:-?run)?|watch\w*|list\w*|collect-?only|no-run|show\w*|print\w*|explain\w*|init|clean|fix\w*|write|if-present|ignore-scripts|updateSnapshot|generate\w*|config-file|filter|workspace-root|manifest-path|root|chdir|exec|eval))(?:=|$)/i;
const LOCAL_BIN = /(?:^|\/)(?:node_modules\/(?:\.bin|@tsrs\/[\w-]+)|\.venv\/(?:bin|Scripts))\/[^/]+$/;
const MANAGER = /^(?:bun|npm|pnpm|yarn)$/;
const SOURCE = /\.(?:[cm]?[jt]sx?|pyi?|rs|vue|svelte)$/i;
const RUST = /^(?:cargo |bun run test:rs$)/;

function runner(command: string): Runner | undefined {
	if (command.length > 8192 || /[^\p{L}\p{N}_@./,+:='" \t|()-]/u.test(command)) return;
	const words: string[] = [];
	for (const token of lexShellCommand(command)) {
		// Quoted test patterns can contain alternatives and groups. The lexer
		// emits unquoted pipes and parentheses as operators, never as words.
		if (token.kind === "separator") {
			if (/[^ \t]/.test(token.raw)) return;
			continue;
		}
		if (!token.value || !/^(?:[^'"]|'[^']*'|"[^"]*")+$/.test(token.raw)) return;
		if (NON_CHECK.test(token.value) && !(token.value === "-v" && words.at(-1) === "pytest")) return;
		words.push(token.value);
	}
	let executable = words.shift();
	if (!executable) return;
	if (executable === "npx" || executable === "bunx") {
		if (words[0] === "--no-install") words.shift();
		executable = words.shift();
		if (!executable || !/^(?:jest|vitest|tsc|tsgo|vue-tsc|eslint|oxlint|biome|vite|next)$/.test(executable)) return;
	} else if (/^python(?:3(?:\.\d+)?)?$/.test(executable) && words[0] === "-m") {
		words.shift();
		executable = words.shift();
		if (!executable || !PYTHON.test(executable)) return;
	}
	if (executable.includes("/") && !LOCAL_BIN.test(executable)) return;
	const bin = path.posix.basename(executable).replace(/\.(?:exe|cmd)$/, "");
	let directory: string | undefined;
	if (MANAGER.test(bin)) {
		if (words.some(arg => /^--workspaces?(?:=|$)/.test(arg))) return;
		const index = words.findIndex(arg => /^(?:--cwd|--prefix|--dir|-C)(?:=|$)/.test(arg));
		if (index !== -1) {
			const option = words[index]!.split("=")[0]!;
			const expected = bin === "npm" ? "--prefix" : bin === "pnpm" ? "--dir" : "--cwd";
			if (option !== expected && !(bin === "pnpm" && option === "-C")) return;
			if (index !== 0 && !(index === 1 && (words[0] === "run" || (bin === "bun" && words[0] === "test")))) return;
			const flag = words.splice(index, 1)[0]!;
			directory = flag === option ? words.splice(index, 1)[0] : flag.slice(option.length + 1);
			if (!directory || directory.startsWith("-")) return;
		}
	}
	if (words.some(arg => /^(?:--cwd|--prefix|--dir|-C)(?:=|$)/.test(arg))) return;
	const check = (kind: Runner["kind"], name = bin): Runner => ({ kind, name, args: words, directory });
	if (bin === "node" && words.shift() === "--test") return check("test", "node --test");
	if (bin === "cargo") {
		const sub = words.shift();
		if (sub === "nextest" && words.shift() === "run") return check("test", "cargo nextest run");
		if (sub === "test") return check("test", "cargo test");
		if (sub === "build") return check("build", "cargo build");
		if (sub === "check") return check("typecheck", "cargo check");
		if (sub === "clippy") return check("diagnostics", "cargo clippy");
		return;
	}
	if (MANAGER.test(bin)) {
		const run = words[0] === "run";
		if (run) words.shift();
		const script = words.shift();
		if (!script || (!run && bin === "npm" && script !== "test")) return;
		const name = `${bin}${run ? " run" : ""} ${script}`;
		if (name === "bun run test:rs" || /^test(?::(?:unit|integration|ci|ts|e2e))?$/.test(script))
			return check("test", name);
		if (/^build(?::[\w-]+)?$/.test(script)) return check("build", name);
		if (/^(?:type-?check|check(?::(?:types|ts|rs))?)$/.test(script)) return check("typecheck", name);
		if (/^(?:lint(?::[\w-]+)?|check:tools)$/.test(script)) return check("diagnostics", name);
		return;
	}
	if (/^(?:pytest|unittest|jest|vitest)$/.test(bin)) return check("test");
	if (/^(?:tsc|tsrs|tsgo|vue-tsc|mypy|pyright|basedpyright)$/.test(bin)) return check("typecheck");
	if (/^(?:eslint|oxlint|flake8)$/.test(bin)) return check("diagnostics");
	if (bin === "ruff" && words.shift() === "check") return check("diagnostics");
	if (bin === "biome" && /^(?:lint|check)$/.test(words.shift() ?? "")) return check("diagnostics");
	if (/^(?:vite|next)$/.test(bin) && words.shift() === "build") return check("build");
}

/** Only supply explicit files; a filter, option value or package name is not a file. */
export function classifyRewardCommand(command: string, cwd: string): RewardCommand | undefined {
	const parsed = runner(command);
	if (!parsed || !path.isAbsolute(cwd)) return;
	const { kind, name, args, directory } = parsed;
	const check: RewardCommand = { kind, cwd: directory ? path.resolve(cwd, directory) : cwd, selection: command };
	const rust = RUST.test(name);
	if (rust || /:(?:rs|native)$/.test(name)) check.languages = ["rs"];
	else if (PYTHON.test(name)) check.languages = ["py"];
	else if (!/ (?:check|build|lint)$/.test(name) || args.includes("--no-script") || name === "bun build")
		check.languages = ["ts", "js"];
	const packages: string[] = [];
	const files: string[] = [];
	for (let i = 0; i < args.length; i++) {
		const arg = args[i]!;
		if (rust && /^(?:--package(?:=|$)|-p)/.test(arg)) {
			const pkg = arg.replace(/^(?:--package|-p)=?/, "") || args[++i];
			if (!pkg || !/^[\w][\w-]*$/.test(pkg)) return;
			packages.push(pkg);
		} else if (kind === "typecheck" && !rust && !PYTHON.test(name) && /^(?:-p|--project)(?:=|$)/.test(arg)) {
			const config = arg.split("=")[1] ?? args[++i];
			if (!config || config.startsWith("-")) return;
			check.cwd = path.resolve(check.cwd, config.endsWith(".json") ? path.dirname(config) : config);
		} else if (
			/^(?:-t|-k|-c|--test-name-pattern|--testNamePattern|--config|--preload|--require|--setupFiles)$/.test(arg)
		) {
			i++;
		} else if (!rust && !arg.startsWith("-")) {
			const file = arg.split("::")[0]!;
			if (SOURCE.test(file)) files.push(file);
		}
	}
	if (packages.length) check.packages = packages;
	if (files.length) {
		if (kind === "test") check.tests = files;
		else check.paths = files;
	}
	return check;
}

const TS_ERROR =
	/(?:\(\d+,\d+\)|:\d+:\d+)\s*[:-]?\s*error TS\d+:|<error file="[^"]+" line="\d+" column="\d+" code="TS\d+">/i;
const TS_OK = /(?:^|\s)No type errors in [1-9][\d,]* files? \[[\d.]+(?:ms|s)\]$/m;
const RUST_ERROR = /(?:^ *error\[E\d+\]:|^ *error: .+\n *--> .+\.rs:\d+:\d+|\.rs:\d+:\d+: error)/m;
const LINT_ERROR =
	/(?:\bFound \d+ warnings? and [1-9]\d* errors?\.|\b[1-9]\d* problems? \([1-9]\d* errors?,|^\s*\d+:\d+\s+error\s|\.pyi?:\d+:\d+: [A-Z]+\d+\b|\[Error\/[^\]]+\])/m;
const LINT_OK =
	/(?:^All checks passed!$|\bFinished in [\d.]+(?:ms|s) on [1-9]\d* files?\b|\bChecked [1-9]\d* files? in [\d.]+(?:ms|s)\b)/m;
const CARGO_OK = /^\s*Finished `[^`]+` (?:profile )?\[[^\]]+\] target\(s\) in [\d.ms ]+$/m;
const BUILD_OK =
	/(?:^Bindings build complete\.$|\bBundled [1-9]\d* modules? in [\d.]+(?:ms|s)|\bbuilt in [\d.]+(?:ms|s)|\bcompiled successfully\b|\bwebpack .+ compiled with \d+ warnings? in \d+ ms)/im;
const BUILD_ERROR =
	/(?:\[vite:[^\]]+\]|(?:\berror:|\[ERROR\]|ERROR in) (?:Could not resolve|Cannot find module|Unexpected token|Expected |No matching export)|\.[cm]?[jt]sx?:\d+:\d+: ERROR:)/;

function lintJson(name: string, body: string): boolean | undefined {
	try {
		const rows: unknown = JSON.parse(body);
		if (!Array.isArray(rows)) return;
		if (
			name === "ruff" &&
			rows.every(row => isRecord(row) && typeof row.filename === "string" && isRecord(row.location))
		)
			return !rows.length;
		if (
			name === "eslint" &&
			rows.length &&
			rows.every(row => isRecord(row) && typeof row.filePath === "string" && Number.isInteger(row.errorCount))
		)
			return rows.every(row => row.errorCount === 0);
	} catch {
		// A partial or mixed machine report cannot certify a check.
	}
}

/** No score for setup failures, interrupted runs, opaque script exits or conflicting reports. */
export function rewardCommandPassed(command: string, output: string, exitCode: number): boolean | undefined {
	const parsed = runner(command);
	if (!parsed) return;
	const { name, kind, args } = parsed;
	if (kind === "test") return hasExecutedTests(name, output, exitCode) ? exitCode === 0 : undefined;
	if (![0, 1, 2, 101].includes(exitCode)) return;
	const body = completedOutput(output, exitCode);
	if (body === undefined) return;
	const passed = exitCode === 0;
	// Only direct invocations of known silent tools can complete without a reporter.
	// Empty package scripts, missing scripts and shell-generated notices are not evidence.
	const silent = !body || body === "(no output, exit code 0)";
	if (silent) {
		if (!passed) return;
		if (/^(?:tsc|tsgo|tsrs|vue-tsc|eslint|flake8)$/.test(name)) return true;
		if (name === "oxlint" && args.includes("--format=unix")) return true;
		if (name === "mypy" && args.includes("--no-error-summary")) return true;
		if (RUST.test(name) && (args.includes("--quiet") || args.includes("-q"))) return true;
		return;
	}
	if (RUST.test(name)) {
		if (RUST_ERROR.test(body)) return exitCode === 101 ? false : undefined;
		return passed && CARGO_OK.test(body) ? true : undefined;
	}
	if (kind === "diagnostics" && (name === "ruff" || name === "eslint") && body.trimStart().startsWith("[")) {
		if (exitCode <= 1 && lintJson(name, body) === passed) return passed;
		return;
	}
	if (
		/(?:unknown (?:command|option|argument)|invalid (?:option|argument)|\busage:|\bno (?:files|inputs) (?:matched|found)|^Skipping (?:check|lint):rs)/im.test(
			body,
		)
	)
		return;
	if (kind === "build") {
		if (BUILD_ERROR.test(body) || TS_ERROR.test(body) || RUST_ERROR.test(body)) return passed ? undefined : false;
		return passed && (BUILD_OK.test(body) || CARGO_OK.test(body) || TS_OK.test(body)) ? true : undefined;
	}
	if (LINT_ERROR.test(body)) return exitCode === 1 ? false : undefined;
	if (kind === "diagnostics") return passed && LINT_OK.test(body) ? true : undefined;
	if (TS_ERROR.test(body) || /\.pyi?:\d+(?::\d+)?\s*[:-] error[: ]/m.test(body) || RUST_ERROR.test(body))
		return passed ? undefined : false;
	if (!passed) return;
	if (
		/^(?:Success: no issues found in [1-9]\d* source files?|0 errors, \d+ warnings, \d+ informations?|Found 0 errors\.)$/m.test(
			body,
		)
	)
		return true;
	if (TS_OK.test(body)) return true;
	if (/ check(?::(?:ts|rs))?$/.test(name) && (LINT_OK.test(body) || CARGO_OK.test(body))) return true;
	// Bun/npm echo the command of a successful, otherwise silent typecheck.
	const launch = /(?:^|\n)(?:\$|>) ((?:tsc|tsrs|tsgo|vue-tsc) --noEmit(?: [\w./-]+)*)$/.exec(body);
	if (launch && !launch[1]!.split(" ").some(arg => NON_CHECK.test(arg))) return true;
}
