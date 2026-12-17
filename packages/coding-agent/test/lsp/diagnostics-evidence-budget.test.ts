import { describe, expect, it } from "bun:test";
import { getDiagnosticsForFile } from "@oh-my-soup/pi-coding-agent/lsp/diagnostics";
import type { Diagnostic, LinterClient, ServerConfig } from "@oh-my-soup/pi-coding-agent/lsp/types";

/** A custom-linter server (no LSP process); names are unique because getLinterClient caches by `serverName:cwd`. */
function linterConfig(name: string, lint: LinterClient["lint"]): ServerConfig {
	return {
		command: name,
		fileTypes: [".py"],
		rootMarkers: [],
		createClient: () => ({ format: async (_filePath, content) => content, lint }),
	};
}

describe("diagnostics reward evidence under the pipeline budget", () => {
	it("a partial timeout cannot turn the healthy sibling's clean report into reward evidence", async () => {
		const outcomes: boolean[] = [];
		const result = await getDiagnosticsForFile(
			"/tmp/oms-lsp-evidence-budget/target.py",
			"/tmp/oms-lsp-evidence-budget",
			[
				["healthy-evidence-linter", linterConfig("healthy-evidence-linter", async () => [])],
				[
					"hung-evidence-linter",
					linterConfig("hung-evidence-linter", () => Promise.withResolvers<Diagnostic[]>().promise),
				],
			],
			{ pipelineBudgetMs: 50, evidence: { content: "speed = 1", report: errored => outcomes.push(errored) } },
		);
		expect(result?.server).toBe("healthy-evidence-linter");
		expect(outcomes).toEqual([]);
	});
});
