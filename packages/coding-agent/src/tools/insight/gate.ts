import type { CleanseParserKind } from "../../cleanse/parsers";

export type GateKind = "format" | "lint" | "types" | "test";

type Lookup = (name: string) => string | undefined;

export interface Recipe {
	kind: GateKind;
	command: string | undefined;
	parser?: CleanseParserKind;
}

/** Use installed binaries with fixed check-only flags, never a project's potentially mutating fmt/lint scripts. */
export function fileGates(python: boolean, manifest: string, lookup: Lookup): Recipe[] {
	function pick(kind: GateKind, choices: [string, string, CleanseParserKind?][]): Recipe {
		// Prefer project-declared tools to unrelated executables on PATH.
		choices.sort(([a], [b]) => Number(manifest.includes(b)) - Number(manifest.includes(a)));
		for (const [name, flags, parser] of choices) {
			const bin = lookup(name);
			if (bin) return { kind, command: flags ? `${bin} ${flags}` : bin, parser };
		}
		return { kind, command: undefined };
	}
	if (python) {
		return [
			pick("format", [
				["ruff", "format --check"],
				["black", "--check"],
			]),
			pick("lint", [
				["ruff", "check --no-fix --output-format=json", "ruff"],
				["flake8", "", "flake8"],
			]),
			pick("types", [
				["mypy", "--no-error-summary --no-pretty --show-column-numbers", "mypy"],
				["ty", "check --output-format concise", "ty"],
				["basedpyright", "--outputjson", "pyright"],
				["pyright", "--outputjson", "pyright"],
			]),
		];
	}
	return [
		pick("format", [
			["oxfmt", "--check"],
			["prettier", "--check"],
			["biome", "format --reporter=json", "biome"],
		]),
		pick("lint", [
			["oxlint", "--format=unix", "oxlint"],
			["eslint", "--format=json", "eslint"],
			["biome", "lint --reporter=json", "biome"],
		]),
	];
}

/** Keep package compiler options, but don't run lifecycle hooks or compound scripts such as root `check`. */
export function typeScriptGate(script: string, lookup: Lookup): string | undefined {
	const match =
		/^(bun check|tsc|tsrs|vue-tsc)((?: +(?:--no-script|--skipLibCheck|--noEmit|--pretty false|(?:-p|--project) [\w./-]+))*)$/.exec(
			script.trim(),
		);
	if (!match) return;
	if (match[1] === "bun check") {
		const bun = lookup("bun");
		if (bun) return `${bun} check --no-script${match[2]!.replace(/ --no-script\b/g, "")}`;
		return;
	}
	const bin = lookup(match[1]!);
	if (bin) return `${bin}${match[2]!.replace(/ --(?:noEmit|pretty false)\b/g, "")} --noEmit --pretty false`;
}

export function crateGates(name: string, lookup: Lookup): Recipe[] {
	const cargo = lookup("cargo");
	const scope = `--package ${name}`;
	return [
		{
			kind: "format",
			command: cargo && lookup("cargo-fmt") && `CARGO_NET_OFFLINE=true ${cargo} fmt ${scope} -- --check`,
		},
		{
			kind: "lint",
			command:
				cargo &&
				lookup("cargo-clippy") &&
				`${cargo} clippy --offline ${scope} --quiet --no-deps --message-format=short -- -D warnings`,
		},
		{ kind: "types", command: cargo && `${cargo} check --offline ${scope} --quiet --message-format=short` },
		{ kind: "test", command: cargo && `${cargo} test --offline ${scope} --quiet --message-format=short` },
	];
}
