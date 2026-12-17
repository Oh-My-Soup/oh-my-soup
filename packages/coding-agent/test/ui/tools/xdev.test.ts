import { describe, expect, test } from "bun:test";
import { staticEnvironment } from "@oh-my-soup/pi-tui/term/paint";
import { loadThemeSync } from "@oh-my-soup/pi-tui/theme/loader";
import "../../../src/ui/styles/tools/index";
import "../../../src/ui/tools/index";
import { writePresenter } from "../../../src/ui/tools/write";
import { ToolCall } from "../../../src/ui/transcript/tool-block";
import { plainToolRows } from "./screens";

const env = () => staticEnvironment(loadThemeSync("dark", { symbolPreset: "ascii" }));

function deviceWrite(id: string, path: string, content: string): ToolCall {
	return new ToolCall({ id, name: "write", label: "Write", args: { path, content } });
}

describe("write xd://<tool> device cards", () => {
	test("a dispatched device shows its tool's result card, not a file write", () => {
		const call = deviceWrite("xd-1", "xd://notes", '{"op":"list"}');
		call.setArgsComplete();
		call.setExecutionStarted();
		call.updateResult(
			{
				content: [{ type: "text", text: "1 note" }],
				details: {
					xdev: {
						tool: "notes",
						mode: "execute",
						args: { op: "list" },
						inner: { notes: [{ key: "build", text: "bun run check" }], storage: "session", scope: "session" },
					},
				},
			},
			false,
		);
		const rows = plainToolRows(call, env()).join("\n");
		expect(rows).toContain("Notes");
		expect(rows).toContain("build: bun run check");
		expect(rows).not.toContain("xd://notes");
	});

	test("a device write waiting behind another call reads as queued under the device's name", () => {
		const call = deviceWrite("xd-2", "xd://lsp", '{"action":"references","symbol":"foo"}');
		call.setArgsComplete();
		expect(plainToolRows(call, env()).join("\n")).toContain("queued lsp");
	});

	test("the compact activity names the device and its verb, not the write path", () => {
		const call = deviceWrite("xd-3", "xd://lsp", '{"action":"references","symbol":"foo"}');
		const args = { path: "xd://lsp", content: '{"action":"references","symbol":"foo"}' };
		expect(writePresenter.activity?.(args, call.state())).toEqual({ label: "lsp", detail: "references foo" });
	});

	test("a plain-text resolution device previews its first line", () => {
		const call = deviceWrite("xd-4", "xd://resolve", "Ship it\nsecond line");
		call.setArgsComplete();
		const rows = plainToolRows(call, env()).join("\n");
		expect(rows).toContain("Resolve");
		expect(rows).toContain("Ship it");
		expect(rows).not.toContain("second line");
	});
});
