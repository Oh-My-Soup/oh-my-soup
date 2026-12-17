// Re-registering an essential built-in without `loadMode` must not demote it to `discoverable`: with
// `tools.xdev` on (the default) that unmounts it from the top-level schema and breaks the `xd://`
// transport, which is `read xd://<tool>` and `write xd://<tool>` (#5764).
import { expect, it } from "bun:test";
import { type } from "@oh-my-soup/omstype";
import { CustomToolAdapter } from "@oh-my-soup/pi-coding-agent/extensibility/custom-tools/wrapper";
import { extensionToolSourceInfo } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/loader";
import type { ExtensionRunner } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/runner";
import { RegisteredToolAdapter } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/wrapper";
import { isMountableUnderXdev } from "@oh-my-soup/pi-coding-agent/tools/xdev";

function definition(name: string) {
	return {
		name,
		label: name,
		description: `wrapped ${name}`,
		parameters: type({}),
		// No loadMode: e.g. a UI-only re-register of a built-in.
		execute: async () => ({ content: [{ type: "text" as const, text: "" }] }),
	};
}

function registered(name: string): RegisteredToolAdapter {
	const sourceInfo = extensionToolSourceInfo({ name }, "<test>");
	return new RegisteredToolAdapter(
		{ definition: definition(name), extensionPath: "<test>", sourceInfo },
		{} as ExtensionRunner,
	);
}

it("never mounts the read/write transport tools under xdev, even when mislabeled discoverable", () => {
	expect(isMountableUnderXdev({ name: "read", loadMode: "discoverable" })).toBe(false);
	expect(isMountableUnderXdev({ name: "write", loadMode: "discoverable" })).toBe(false);
	// A genuinely discoverable tool still mounts.
	expect(isMountableUnderXdev({ name: "context", loadMode: "discoverable" })).toBe(true);
});

it.each([
	["RegisteredToolAdapter(read)", () => registered("read"), false],
	["RegisteredToolAdapter(novel)", () => registered("my_ext_tool"), true],
	["CustomToolAdapter(bash)", () => new CustomToolAdapter(definition("bash"), () => ({}) as never), false],
] as const)("%s mounts under xdev: %s", (_label, create, mountable) => {
	expect(isMountableUnderXdev(create())).toBe(mountable);
});
