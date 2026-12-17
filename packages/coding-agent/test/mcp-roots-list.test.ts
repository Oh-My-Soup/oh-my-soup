import { expect, it } from "bun:test";
import * as os from "node:os";
import * as path from "node:path";
import * as url from "node:url";
import { projectRoots } from "@oh-my-soup/pi-coding-agent/mcp/client";
import { toJsonRpcError } from "@oh-my-soup/pi-coding-agent/mcp/types";

it("answers roots/list with the project directory as one encoded file root", () => {
	const projectDir = path.join(os.tmpdir(), "project root #");
	const [root, ...rest] = projectRoots(projectDir);
	expect(rest).toEqual([]);
	// `#` and spaces must be percent-encoded, or the server reads a truncated path.
	expect(root!.uri).not.toContain("#");
	expect(url.fileURLToPath(root!.uri)).toBe(projectDir);
	expect(root!.name).toBe("project root #");
});

it.each([
	["Error carrying a numeric code", Object.assign(new Error("not found"), { code: -32601 }), -32601, "not found"],
	["ordinary Error", new Error("boom"), -32603, "boom"],
	["Error with system code", Object.assign(new Error("bad"), { code: "ENOENT" }), -32603, "bad"],
	["plain protocol error", { code: -32601, message: "Method not found" }, -32601, "Method not found"],
	["missing message", { code: 42 }, -32603, "Internal error"],
	["missing code", { message: "hi" }, -32603, "Internal error"],
	["primitive", "string error", -32603, "Internal error"],
	["null", null, -32603, "Internal error"],
] as const)("serializes %s", (_name, error, code, message) => {
	expect(toJsonRpcError(error)).toEqual({ code, message });
});
