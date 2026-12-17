// Runs the shipped IDA worker script under the real supervisor, with permissive stand-ins for
// idalib's Python modules, so the protocol loop is exercised without an IDA install.
import { afterAll, beforeAll, describe, expect, it } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { DISASM_BACKENDS, type WorkerRuntime } from "@oh-my-soup/pi-coding-agent/disasm/backend";
import type { DatabaseLocation } from "@oh-my-soup/pi-coding-agent/disasm/store";
import { DisasmWorker } from "@oh-my-soup/pi-coding-agent/disasm/supervisor";
import { acquireFileLock, TempDir } from "@oh-my-soup/pi-utils";
import { waitFor } from "../fixtures/daemon-harness";

const pythonPath = Bun.env.PYTHON ?? Bun.which("python3") ?? Bun.which("python");

/** Permissive stand-ins for idalib's modules so `worker.py` runs its real protocol loop without IDA. */
const STUB = `
class _Any:
    def __init__(self, *args, **kwargs):
        pass
    def __call__(self, *args, **kwargs):
        return _Any()
    def __getattr__(self, name):
        return _Any()
    def __iter__(self):
        return iter(())
    def __bool__(self):
        return False
    def hook(self):
        return True

def module_getattr(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return type(name, (_Any,), {})
`;
const STUB_MODULE = "from _oms_ida_stub import _Any, module_getattr as __getattr__\n";
const STUB_MODULES = [
	"idapro",
	"ida_auto",
	"ida_bytes",
	"ida_funcs",
	"ida_hexrays",
	"ida_idaapi",
	"ida_idp",
	"ida_lines",
	"ida_loader",
	"ida_nalt",
	"ida_name",
	"ida_segment",
	"ida_typeinf",
	"ida_ua",
	"ida_xref",
	"idautils",
];
const STUB_DATABASE = `${STUB_MODULE}
class Database(_Any):
    module = "stub.bin"
    format = "stub"
    architecture = "metapc"
    bitness = 64

    @classmethod
    def open(cls, *args, **kwargs):
        return cls()

    def close(self, save=False):
        pass
`;

/** Interpreter and environment that import the stand-in modules written under `dir`. */
async function stubRuntime(python: string, dir: string): Promise<WorkerRuntime> {
	const stubs = path.join(dir, "stubs");
	await Bun.write(path.join(stubs, "_oms_ida_stub.py"), STUB);
	for (const name of STUB_MODULES) await Bun.write(path.join(stubs, `${name}.py`), STUB_MODULE);
	// The worker compares the SDK version at import time; a stand-in class would not compare.
	await Bun.write(path.join(stubs, "ida_pro.py"), "IDA_SDK_VERSION = 950\n");
	await Bun.write(path.join(stubs, "ida_domain", "__init__.py"), STUB_DATABASE);
	await Bun.write(path.join(stubs, "ida_domain", "database.py"), STUB_MODULE);
	await Bun.write(path.join(stubs, "ida_domain", "xrefs.py"), STUB_MODULE);
	const env: Record<string, string> = {};
	for (const key in process.env) {
		const value = process.env[key];
		if (value !== undefined) env[key] = value;
	}
	env.PYTHONPATH = stubs;
	env.PYTHONUNBUFFERED = "1";
	env.PYTHONIOENCODING = "utf-8";
	return { pythonPath: python, env };
}

interface ExecResult {
	value: string | null;
	error: string | null;
}

describe.skipIf(!pythonPath)("IDA worker protocol", () => {
	let tmp: TempDir;
	let worker: DisasmWorker;

	beforeAll(async () => {
		if (!pythonPath) throw new Error("no Python interpreter on PATH");
		tmp = TempDir.createSync("oms-ida-worker-test-");
		const dir = tmp.path();
		const loc: DatabaseLocation = {
			id: "stub",
			dir,
			sourcePath: path.join(dir, "stub.i64"),
			stagedPath: path.join(dir, "stub.i64"),
			kind: "inplace",
			openPath: path.join(dir, "stub.i64"),
			isNew: false,
			lockTarget: path.join(dir, "stub.i64"),
		};
		const runtime = await stubRuntime(pythonPath, dir);
		const lock = await acquireFileLock(loc.lockTarget);
		try {
			worker = await DisasmWorker.spawn(DISASM_BACKENDS.ida, loc, runtime, lock, {
				endpoint: tmp.join("worker.sock"),
				logPath: tmp.join("worker.log"),
			});
		} catch (error) {
			lock.release();
			throw error;
		}
		await worker.open(loc);
	});

	afterAll(async () => {
		if (worker) {
			const { endpoint } = worker.state();
			await worker.close({ save: false }).catch(() => {});
			if (worker.running) await worker.kill();
			// The supervisor removes the endpoint last, a moment after the process is gone.
			await waitFor(() => !fs.existsSync(endpoint), `the supervisor to clean up ${endpoint}`);
		}
		await tmp?.remove();
	});

	it("reports the loader facts of the opened database", () => {
		expect(worker.opened).toBe(true);
		expect(worker.info).toEqual({ module: "stub.bin", format: "stub", arch: "metapc", bitness: 64 });
	});

	it("interrupts a running exec and keeps answering the next request on the same worker", async () => {
		const pid = worker.pid;
		const interrupted = await worker.request<ExecResult>("exec", { code: "while True: pass" }, { timeoutMs: 300 });
		expect(interrupted.error).toContain("KeyboardInterrupt");

		const next = await worker.request<ExecResult>("exec", { code: "6 * 7" });
		expect(next).toMatchObject({ value: "42", error: null });
		expect(worker.pid).toBe(pid);
	});

	it("contains an interrupt that arrives while uninterruptible native code runs", async () => {
		const pid = worker.pid;
		// `sum` over a range runs in C with no bytecode boundary, so the interrupt can only fire after it returns.
		const late = await worker.request<ExecResult>(
			"exec",
			{ code: "x = sum(range(60_000_000))\nx" },
			{ timeoutMs: 100 },
		);
		expect(late.value === "1799999970000000" || late.error?.includes("KeyboardInterrupt")).toBe(true);

		for (let i = 0; i < 5; i++) {
			const next = await worker.request<ExecResult>("exec", { code: `${i} + 1` });
			expect(next).toMatchObject({ value: String(i + 1), error: null });
		}
		expect(worker.pid).toBe(pid);
	});
});
