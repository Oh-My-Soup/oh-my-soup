// The `ida` tool drives IDA through the generic disassembler client with the backend fixed to IDA,
// independent of `disassembler.backend`; these tests pin that routing and the `ida.enabled` gate.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, spyOn, vi } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { cfgDisasmBackend } from "@oh-my-soup/pi-coding-agent/disasm/active";
import { DISASM_BACKENDS } from "@oh-my-soup/pi-coding-agent/disasm/backend";
import * as client from "@oh-my-soup/pi-coding-agent/disasm/client";
import { locateDatabase } from "@oh-my-soup/pi-coding-agent/disasm/store";
import { cfgIdaAvailable, cfgIdaInstall } from "@oh-my-soup/pi-coding-agent/ida/install";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/sdk";
import { IdaTool } from "@oh-my-soup/pi-coding-agent/tools/ida";
import { getAgentDir, setAgentDir } from "@oh-my-soup/pi-utils";

const BOUNDARY = "open boundary reached";

let withIdalib: string;
let withoutIdalib: string;

beforeAll(async () => {
	withIdalib = await fs.mkdtemp(path.join(os.tmpdir(), "ida-install-"));
	withoutIdalib = await fs.mkdtemp(path.join(os.tmpdir(), "ida-empty-"));
	for (const lib of ["libidalib.dylib", "libidalib.so", "idalib.dll"]) {
		await Bun.write(path.join(withIdalib, lib), "");
	}
});

afterAll(async () => {
	await fs.rm(withIdalib, { recursive: true, force: true });
	await fs.rm(withoutIdalib, { recursive: true, force: true });
});

describe("IDA tool availability", () => {
	it("exposes the tool when the configured install ships idalib", () => {
		const settings = Settings.isolated({ "ida.installDir": withIdalib });
		expect(cfgIdaInstall.get(settings)).toBe(withIdalib);
		expect(cfgIdaAvailable.get(settings)).toBe(true);
	});

	it("hides the tool when the configured install lacks idalib, without falling back", () => {
		expect(cfgIdaAvailable.get(Settings.isolated({ "ida.installDir": withoutIdalib }))).toBe(false);
	});

	it("hides the tool when ida.enabled is off even with a valid install", () => {
		expect(cfgIdaAvailable.get(Settings.isolated({ "ida.enabled": false, "ida.installDir": withIdalib }))).toBe(
			false,
		);
	});

	it.each(["ghidra", "binja", "none"])(
		"keeps the tool available while disassembler.backend=%s routes read and dsm elsewhere",
		backend => {
			const settings = Settings.isolated({ "disassembler.backend": backend, "ida.installDir": withIdalib });
			expect<string | undefined>(cfgDisasmBackend.get(settings)).not.toBe("ida");
			expect(cfgIdaAvailable.get(settings)).toBe(true);
		},
	);
});

describe("IDA tool database resolution", () => {
	let root: string;
	let originalAgentDir: string;
	let session: ToolSession;

	beforeEach(async () => {
		// Resolved up front: macOS temp directories sit behind a symlink.
		root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), "ida-tool-")));
		originalAgentDir = getAgentDir();
		setAgentDir(path.join(root, "agent"));
		session = {
			cwd: root,
			hasUI: false,
			getSessionFile: () => null,
			getSessionSpawns: () => "*",
			// Another backend is active: the `ida` tool must still open IDA databases.
			settings: Settings.isolated({ "disassembler.backend": "ghidra", "ida.installDir": withIdalib }),
		};
	});

	afterEach(async () => {
		vi.restoreAllMocks();
		setAgentDir(originalAgentDir);
		await fs.rm(root, { recursive: true, force: true });
	});

	async function binary(name: string): Promise<string> {
		const file = path.join(root, name);
		await Bun.write(file, Buffer.from("\u007fELF fixture"));
		return file;
	}

	it("opens an edit target as an IDA database whichever backend is active", async () => {
		const file = await binary("server");
		spyOn(client, "findOpenDatabase").mockResolvedValue(undefined);
		const acquire = spyOn(client, "acquireDatabase").mockImplementation(async () => {
			throw new Error(BOUNDARY);
		});

		await expect(
			new IdaTool(session).execute("ida", { action: "rename", db: "server", target: "sub_401000", name: "parse" }),
		).rejects.toThrow(BOUNDARY);
		expect(acquire).toHaveBeenCalledTimes(1);
		const [, backend, sourcePath, options] = acquire.mock.calls[0];
		expect(backend).toBe("ida");
		expect(sourcePath).toBe(file);
		expect(options?.arch).toBeUndefined();
	});

	it("never opens a database for save or close, and names the IDA database it looked for", async () => {
		const file = await binary("server");
		const loc = await locateDatabase(DISASM_BACKENDS.ida, file);
		const find = spyOn(client, "findOpenDatabase").mockResolvedValue(undefined);
		const acquire = spyOn(client, "acquireDatabase");

		const tool = new IdaTool(session);
		await expect(tool.execute("ida", { action: "close", db: "server" })).rejects.toThrow("server is not open");
		await expect(tool.execute("ida", { action: "save", db: "server" })).rejects.toThrow("server is not open");
		expect(acquire).not.toHaveBeenCalled();
		expect(find).toHaveBeenCalledWith("ida", loc.id);
		expect(loc.dir).toBe(path.join(getAgentDir(), DISASM_BACKENDS.ida.storeDir, loc.id));
	});

	it("asks for a db when none is open and refuses a missing path", async () => {
		spyOn(client, "listDatabases").mockResolvedValue([]);
		spyOn(client, "findOpenDatabase").mockResolvedValue(undefined);
		const tool = new IdaTool(session);

		await expect(tool.execute("ida", { action: "save" })).rejects.toThrow(
			"No IDA database open; pass db=<binary path>",
		);
		await expect(tool.execute("ida", { action: "open", db: "missing.bin" })).rejects.toThrow(
			"db not found: missing.bin",
		);
	});
});
