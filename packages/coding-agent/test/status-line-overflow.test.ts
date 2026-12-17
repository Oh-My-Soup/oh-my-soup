/**
 * Status-line segments under pressure: the session name's accent follows the
 * `sessionAccent` setting, the path segment shrinks with its `maxLength`
 * option, and a bar too narrow for every segment drops the model before the
 * working directory.
 */
import { describe, expect, it } from "bun:test";
import type { StatusLineSettings } from "@oh-my-soup/pi-coding-agent/modes/view-model/status-line/types";
import { effectiveStatusSettings, segmentView } from "@oh-my-soup/pi-coding-agent/ui/status/segments";
import { visibleWidth } from "@oh-my-soup/pi-tui/text/width";
import { segmentText, statusFacts, statusText } from "./helpers/session-status-line";
import { useInMemorySettings } from "./helpers/ucodingagen13";

useInMemorySettings();

describe("status line segments under pressure", () => {
	it("paints the session name with the session accent only when enabled", () => {
		const nameTokens = (sessionAccent: boolean) =>
			(
				segmentView(
					"session_name",
					statusFacts({ sessionName: "Named session" }),
					effectiveStatusSettings({ preset: "custom", sessionAccent }),
				)?.look.pieces ?? []
			).flatMap(piece => ("t" in piece && piece.s ? [piece.s] : []));
		expect(nameTokens(true)).toContain("sessionAccent");
		expect(nameTokens(false)).toContain("accent");
		expect(nameTokens(false)).not.toContain("sessionAccent");
	});

	it("joins the plain bar's segments with the configured separator, a dot for the powerline styles", () => {
		const facts = statusFacts({ sessionName: "Named", usage: { ...statusFacts().usage, cost: 1.5 } });
		const bar = (separator?: StatusLineSettings["separator"]) =>
			statusText({ preset: "custom", leftSegments: [], rightSegments: ["session_name", "cost"], separator }, facts);
		expect(bar()).toMatch(/Named · .*\$1\.50/);
		expect(bar("powerline")).toMatch(/Named · .*\$1\.50/);
		expect(bar("pipe")).toMatch(/Named │ .*\$1\.50/);
		expect(bar("none")).toMatch(/Named {2}\S*\$1\.50/);
	});

	it("truncates the path with an ellipsis, narrowing monotonically down to a visible stub", () => {
		const cwd = "/home/user/oms-overflow-very-long-directory-name-for-testing-abcdef/nested/leaf";
		const pathText = (maxLength: number) =>
			segmentText("path", statusFacts({ cwd, home: "/home/user" }), {
				preset: "custom",
				segmentOptions: { path: { maxLength, abbreviate: false, stripWorkPrefix: false } },
			}) ?? "";
		expect(pathText(10)).toContain("…");
		const widths = [200, 40, 20, 10, 4].map(maxLength => visibleWidth(pathText(maxLength)));
		for (let i = 1; i < widths.length; i++) expect(widths[i]).toBeLessThanOrEqual(widths[i - 1]!);
		expect(widths[3]).toBeLessThan(widths[0]!);
		expect(widths[4]).toBeGreaterThan(0);
	});

	it("keeps the head of the path when truncate is end", () => {
		const cwd = "/home/user/monorepo-root/packages/very-long-package-name/src/deeply/nested/leaf";
		const pathText = (truncate?: "start" | "end") =>
			segmentText("path", statusFacts({ cwd, home: "/home/user" }), {
				preset: "custom",
				segmentOptions: { path: { maxLength: 24, abbreviate: false, stripWorkPrefix: false, truncate } },
			}) ?? "";
		const head = pathText("end");
		expect(head).toBe("/home/user/monorepo-roo…");
		expect(head).not.toContain("leaf");
		// Cut in terminal cells, so wide path components stay within maxLength.
		const wide = segmentText("path", statusFacts({ cwd: "/home/user/项目仓库/包/源代码/叶子", home: "/home/user" }), {
			preset: "custom",
			segmentOptions: { path: { maxLength: 16, abbreviate: false, stripWorkPrefix: false, truncate: "end" } },
		});
		expect(wide).toEndWith("…");
		expect(visibleWidth(wide ?? "")).toBeLessThanOrEqual(16);
		const tail = pathText();
		expect(tail).toContain("leaf");
		expect(tail).not.toContain("monorepo-root");
		expect(pathText("start")).toBe(tail);
	});

	it("drops the model segment before the cwd path when both cannot fit", () => {
		const modelName = `MODEL_SHOULD_DROP_${"x".repeat(24)}`;
		const settings: StatusLineSettings = {
			preset: "custom",
			leftSegments: ["pi", "model", "path"],
			rightSegments: [],
			separator: "none",
			sessionAccent: false,
			transparent: true,
			segmentOptions: {
				model: { showThinkingLevel: false },
				path: { abbreviate: false, maxLength: 32, stripWorkPrefix: false },
			},
		};
		const facts = statusFacts({
			model: { id: modelName, name: modelName, thinking: false },
			cwd: "/tmp/root/cwdxyz",
			home: "/home/user",
		});
		expect(statusText(settings, facts, 160)).toContain(modelName);
		const narrow = statusText(settings, facts, 40);
		expect(narrow).toContain("xyz");
		expect(narrow).not.toContain("MODEL_SHOULD_DROP");
	});
});

describe("overflow: path shrinks before git is dropped", () => {
	const branch = "feat/long-branch-name";
	const settings: StatusLineSettings = {
		preset: "custom",
		leftSegments: ["path", "git"],
		rightSegments: [],
		separator: "none",
		sessionAccent: false,
		transparent: true,
		segmentOptions: { path: { abbreviate: false, maxLength: 160, stripWorkPrefix: false } },
	};
	const facts = statusFacts({
		cwd: "/tmp/oms-overflow-a-very-long-worktree-directory-name-here/leafdir",
		home: "/home/user",
		git: { branch, status: null, pr: null },
	});

	it("is a no-op when there is enough space", () => {
		const wide = statusText(settings, facts, 200);
		expect(wide).toContain(facts.cwd);
		expect(wide).toContain(branch);
	});

	it("keeps the git segment when shrinking the path is enough", () => {
		const pathWidth = visibleWidth(segmentText("path", facts, settings) ?? "");
		const gitWidth = visibleWidth(segmentText("git", facts, settings) ?? "");
		// Fits a shrunken path beside the branch, not the full path.
		const tight = statusText(settings, facts, Math.floor(pathWidth * 0.5) + gitWidth + 10);
		expect(tight).toContain(branch);
		expect(tight).toContain("…");
		expect(tight).not.toContain(facts.cwd);
	});

	it("drops git only when the bar is too narrow even for the shrunken path", () => {
		expect(statusText(settings, facts, 12)).not.toContain(branch);
	});
});
