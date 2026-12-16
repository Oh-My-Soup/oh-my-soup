import { describe, expect, it } from "bun:test";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { BUILTIN_TOOLS, type ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { BashTool } from "@oh-my-soup/pi-coding-agent/tools/bash";
import { BenchTool } from "@oh-my-soup/pi-coding-agent/tools/insight/bench";
import { Process } from "@oh-my-soup/pi-natives";
import { TempDir } from "@oh-my-soup/pi-utils";

async function localSession(cwd: string, settings = Settings.isolated()): Promise<ToolSession> {
	const session: ToolSession = {
		cwd,
		settings,
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
	};
	const bash = await BUILTIN_TOOLS.bash(session);
	if (!bash) throw new Error("Missing built-in bash tool");
	session.getToolForEvalBridge = name => (name === "bash" ? bash : undefined);
	return session;
}

const variants = ["A", "B"].map(name => ({ name, argv: [process.execPath, "fixture.js", name] }));

describe("bench", () => {
	it("rotates launches, excludes warmups and substitutes literal inputs once without a shell", async () => {
		await using dir = await TempDir.create("bench-order-");
		const input = "two words; $(echo x) {seed} $&";
		await Bun.write(
			dir.join("fixture.js"),
			`
			const [name, input, seed] = process.argv.slice(2);
			require('node:fs').appendFileSync('order', name);
			if (input !== ${JSON.stringify(input)} || seed !== 'seed=29') process.exitCode = 2;
			console.log(input, seed);
		`,
		);
		const tool = new BenchTool(await localSession(dir.absolute()));
		const result = await tool.execute("rotate", {
			variants: variants.map(({ name, argv }) => ({ name, argv: [...argv, "{input}", "seed={seed}"] })),
			warmups: 1,
			samples: 2,
			inputs: [input],
			seed: 29,
		});
		expect(await Bun.file(dir.join("order")).text()).toBe("ABBAAB");
		expect(result.isError).not.toBe(true);
		const text = result.content.find(item => item.type === "text")?.text;
		expect(text).toContain("Exact match");
		expect(text).toContain("n=2 wall median");
		expect(text).toContain("p95");
		expect(text).toContain("MAD");
		expect(text).toContain("95% CI unavailable");
	});

	it("compares raw non-UTF-8 bytes, stderr and fresh files and identifies the first differing offsets", async () => {
		await using dir = await TempDir.create("bench-compare-");
		await Bun.write(
			dir.join("fixture.js"),
			`
			const name = process.argv[2];
			process.stdout.write(Buffer.from([0, name === 'A' ? 0xfe : 0xfd]));
			process.stderr.write('warning: ' + name);
			require('node:fs').writeFileSync('out.bin', name === 'A' ? 'ok' : 'ok!');
		`,
		);
		const tool = new BenchTool(await localSession(dir.absolute()));
		const result = await tool.execute("compare", { mode: "compare", variants, files: ["out.bin"] });
		expect(result.isError).toBe(true);
		const text = result.content.find(item => item.type === "text")?.text;
		expect(text).toContain("stdout byte 1: 0xfe");
		expect(text).toContain("0xfd");
		expect(text).toContain("stderr byte 9");
		expect(text).toContain("out.bin byte 2: EOF");
		expect(text).not.toContain("wall median");
	});

	it("never certifies identical failures, oversized output or another variant's leftover file", async () => {
		await using dir = await TempDir.create("bench-incomplete-");
		const tool = new BenchTool(await localSession(dir.absolute()));
		const fixture = dir.join("fixture.js");
		await Bun.write(fixture, "process.exitCode = 9;");
		const failed = await tool.execute("failure", { mode: "compare", variants });
		expect(failed.isError).toBe(true);
		expect(failed.content.find(item => item.type === "text")?.text).toContain("B: exit 9");
		await Bun.write(fixture, "process.stdout.write(Buffer.alloc(1024 * 1024 + 1));");
		await expect(tool.execute("cap", { mode: "compare", variants })).rejects.toThrow("stdout exceeded");
		await Bun.write(fixture, "if (process.argv[2] === 'A') require('node:fs').writeFileSync('result', 'first');");
		await expect(tool.execute("stale", { mode: "compare", variants, files: ["result"] })).rejects.toThrow(
			"fresh snapshot",
		);
	});

	it("authorizes every expanded input before launching any program, including on a bare SDK bridge", async () => {
		await using dir = await TempDir.create("bench-policy-");
		await Bun.write(dir.join("fixture.js"), "require('node:fs').writeFileSync('started', 'yes');");
		const session = await localSession(
			dir.absolute(),
			Settings.isolated({
				"bash.patterns": [{ match: "*blocked-input*", approval: "deny" }],
			}),
		);
		const tool = new BenchTool(session);
		await expect(
			tool.execute("policy", {
				mode: "compare",
				variants: variants.map(({ name, argv }) => ({ name, argv: [...argv, "{input}"] })),
				inputs: ["ok", "blocked-input"],
			}),
		).rejects.toThrow("bash pattern");
		await expect(tool.execute("outside", { variants, files: ["../outside"] })).rejects.toThrow("workspace-relative");
		await expect(tool.execute("over", { variants, inputs: ["a", "b", "c"], samples: 32 })).rejects.toThrow("128");
		session.getClientBridge = () => ({ capabilities: { terminal: true } });
		await expect(tool.execute("client", { variants })).rejects.toThrow("client-managed");
		delete session.getClientBridge;
		delete session.getToolForEvalBridge;
		await expect(tool.execute("disabled", { variants })).rejects.toThrow("built-in bash");
		const denied = new BenchTool(
			await localSession(dir.absolute(), Settings.isolated({ "tools.approval": { bash: "deny" } })),
		);
		await expect(denied.execute("denied", { variants })).rejects.toThrow("blocked by user policy");
		const prompt = new BenchTool(
			await localSession(dir.absolute(), Settings.isolated({ "tools.approval": { bash: "prompt" } })),
		);
		await expect(prompt.execute("prompt", { variants })).rejects.toThrow("interactive Bash approval");
		expect(await Bun.file(dir.join("started")).exists()).toBe(false);
	});

	it("cannot turn a missing benchmark context into a shell command", async () => {
		await using dir = await TempDir.create("bench-reserved-");
		const bash = new BashTool(await localSession(dir.absolute()));
		await expect(bash.execute("oms-bench-approval-expired", { command: "echo stale" })).rejects.toThrow("expired");
	});

	it("terminates descendants on the global deadline", async () => {
		await using dir = await TempDir.create("bench-timeout-");
		// Real subprocesses and OS tree termination don't observe the test runner's fake clock.
		await Bun.write(
			dir.join("fixture.js"),
			`
			const child = Bun.spawn([process.execPath, '-e', 'setTimeout(() => {}, 15000)'], {stdout:'inherit', stderr:'inherit'});
			require('node:fs').writeFileSync('pid', String(child.pid));
			setTimeout(() => {}, 15000);
		`,
		);
		const tool = new BenchTool(await localSession(dir.absolute()));
		await expect(tool.execute("timeout", { mode: "compare", variants, timeout: 1 })).rejects.toThrow("timed out");
		const child = Process.fromPid(Number(await Bun.file(dir.join("pid")).text()));
		if (child) {
			try {
				expect(await child.waitForExit({ timeoutMs: 1000 })).toBe(true);
			} finally {
				child.killTree();
			}
		}
	});
});
