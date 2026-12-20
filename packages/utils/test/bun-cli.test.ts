/**
 * Verifies Bun CLI resolution across source, JIT compiled, and native AOT
 * compiled distributions. Native Bun AOT binaries omit the Bun CLI frontend
 * and exit 70 on `BUN_BE_BUN=1`, so they must resolve an external `bun`
 * binary rather than self-reentering `process.execPath`.
 */
import { describe, expect, test } from "bun:test";
import * as path from "node:path";
import { resolveBunCliInvocation } from "../src/bun-cli";
import { getBunStubDir } from "../src/dirs";

describe("resolveBunCliInvocation", () => {
	test("source runs invoke process.execPath directly without BUN_BE_BUN", () => {
		const invocation = resolveBunCliInvocation({ compiled: false });
		expect(invocation).toEqual({ executable: process.execPath, env: {} });
	});

	test("non-AOT compiled binaries re-enter the compiled executable with BUN_BE_BUN=1", () => {
		const invocation = resolveBunCliInvocation({
			compiled: true,
			aot: false,
			compiledExecutable: "/opt/oms/oms",
		});
		expect(invocation).toEqual({
			executable: "/opt/oms/oms",
			env: { BUN_BE_BUN: "1" },
		});
	});

	test("AOT compiled binaries resolve an external bun binary without BUN_BE_BUN and ignore self or eval stub", () => {
		const stubBun = path.join(getBunStubDir(), process.platform === "win32" ? "bun.exe" : "bun");
		const externalBun = "/usr/local/bin/bun";
		const invocation = resolveBunCliInvocation({
			compiled: true,
			aot: true,
			compiledExecutable: "/home/user/.local/bin/oms",
			env: { PATH: `${getBunStubDir()}:/usr/local/bin` },
			// First lookup hits the eval stub; fallback search must skip it and find real bun.
			which: () => stubBun,
			isExecutable: candidate => candidate === stubBun || candidate === externalBun,
		});
		expect(invocation).toEqual({ executable: externalBun, env: {} });
	});

	test("AOT compiled binaries throw an actionable error when no external bun CLI exists", () => {
		expect(() =>
			resolveBunCliInvocation({
				compiled: true,
				aot: true,
				compiledExecutable: "/home/user/.local/bin/oms",
				env: { PATH: "/nonexistent" },
				which: () => "/home/user/.local/bin/oms",
				isExecutable: () => false,
			}),
		).toThrow(/install Bun from https:\/\/bun\.sh/);
	});
});
