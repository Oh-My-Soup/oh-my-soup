import { describe, expect, it } from "bun:test";
import { renderWorkflowNotice } from "@oh-my-soup/pi-coding-agent/modes/magic-keywords";
import { containsMagicKeyword } from "@oh-my-soup/pi-coding-agent/session/magic-keywords";
import { magicKeywordDecorator } from "@oh-my-soup/pi-coding-agent/ui/composer/magic-keywords";

const containsWorkflow = (text: string) => containsMagicKeyword(text, "workflowz");
const decorateWorkflow = magicKeywordDecorator(() => [{ word: "workflowz", hue: [30, 150] }]);
/** The substrings the composer glows in `text`. */
const highlightWorkflow = (text: string) => decorateWorkflow(text).map(({ from, to }) => text.slice(from, to));

describe("workflow keyword detection", () => {
	it("matches the lowercase trigger word delimited by whitespace or a string edge", () => {
		expect(containsWorkflow("workflowz")).toBe(true);
		expect(containsWorkflow("please workflowz this rollout")).toBe(true);
		expect(containsWorkflow("design the workflowz")).toBe(true);
		expect(containsWorkflow("run these workflowz")).toBe(true);
	});

	it("matches the lowercase trigger word beside prose punctuation and quotes", () => {
		for (const text of ["do it. workflowz.", "please workflowz, then report", 'say "workflowz" now']) {
			expect(containsWorkflow(text)).toBe(true);
		}
	});

	it("ignores old triggers, casing, inflections, and path-embedded forms", () => {
		expect(containsWorkflow("workflow")).toBe(false);
		expect(containsWorkflow("workflows")).toBe(false);
		expect(containsWorkflow("Workflowz")).toBe(false);
		expect(containsWorkflow("WORKFLOWZ")).toBe(false);
		expect(containsWorkflow("workflowzed the build")).toBe(false);
		expect(containsWorkflow("reworkflowz everything")).toBe(false);
		// A path/extension must not trigger even though sentence punctuation does.
		expect(containsWorkflow("packages/coding-agent/test/modes/workflowz.test.ts")).toBe(false);
		expect(containsWorkflow("nothing to see here")).toBe(false);
	});
});
describe("workflow notice", () => {
	it("defaults to workpools and hides eval-defined tools when disabled", () => {
		const context = {
			tools: ["task", "eval"],
			scoutAvailable: true,
			py: true,
			js: false,
			freshAgents: false,
			perCallModel: false,
		};
		const enabled = renderWorkflowNotice({ ...context, evalTools: true });
		const disabled = renderWorkflowNotice({ ...context, evalTools: false });
		expect(enabled).toContain("Default to `workpool()`");
		expect(enabled).toContain("`@tool`");
		expect(disabled).toContain("Default to `workpool()`");
		expect(disabled).not.toContain("`@tool`");
		expect(disabled).not.toContain("tools=None");
	});
});

describe("workflow keyword highlighting", () => {
	it("decorates exactly the keyword span", () => {
		const [decoration, ...rest] = decorateWorkflow("please workflowz this");
		expect(rest).toEqual([]);
		expect(decoration).toMatchObject({ from: 7, to: 16 });
	});

	it("decorates punctuation-adjacent prose", () => {
		expect(highlightWorkflow('please "workflowz," then continue')).toEqual(["workflowz"]);
	});

	it("leaves text without the standalone keyword undecorated", () => {
		// Probe hits the substring but token/path boundaries fail — no decoration.
		expect(highlightWorkflow("workflowzed builds")).toEqual([]);
		expect(highlightWorkflow("Workflowz this")).toEqual([]);
		expect(highlightWorkflow("packages/coding-agent/test/modes/workflowz.test.ts")).toEqual([]);
	});
});
