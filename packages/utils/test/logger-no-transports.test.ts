import { afterAll, expect, it, spyOn } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { logger } from "@oh-my-soup/pi-utils";

// Regression: `setTransports({ file: false, console: false })` left the shared singleton with zero transports but not
// silent, so every later emit — in any later test file of the process — `console.error`'d "[winston] Attempt to write
// logs with no transports…". Disabling all transports must be a clean no-op.

const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-logger-no-transports-"));

afterAll(() => {
	logger.setTransports({ file: false, console: false });
	fs.rmSync(tempDir, { force: true, recursive: true });
});

it("logger does not warn on emit when every transport is disabled", () => {
	// Ensure the singleton exists, then drop all transports at runtime.
	logger.setTransports({ file: tempDir, console: false });
	logger.info("no-transports-warmup");
	logger.setTransports({ file: false, console: false });
	const errorSpy = spyOn(console, "error");
	try {
		logger.warn("OAuth token refresh failed", { provider: "unit-oauth-select", error: "Error: invalid_grant" });
	} finally {
		errorSpy.mockRestore();
	}
	const warnings = errorSpy.mock.calls
		.flat()
		.filter(arg => String(arg).includes("Attempt to write logs with no transports"));
	expect(warnings).toEqual([]);
});

it("logger resumes writing once a transport is re-enabled", async () => {
	logger.setTransports({ file: false, console: false });
	// Re-attaching a transport must clear the silent flag set above.
	logger.setTransports({ file: tempDir, console: false });
	logger.warn("no-transports-resume-fixture");

	let found = false;
	for (let i = 0; i < 40 && !found; i++) {
		for (const f of fs.readdirSync(tempDir).filter(n => n.startsWith("oms.") && n.endsWith(".log"))) {
			if (fs.readFileSync(path.join(tempDir, f), "utf8").includes("no-transports-resume-fixture")) {
				found = true;
				break;
			}
		}
		if (!found) await Bun.sleep(25);
	}
	expect(found).toBe(true);
});
