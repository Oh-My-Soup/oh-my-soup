import { afterEach, describe, expect, it, vi } from "bun:test";
import { downloadFile } from "@oh-my-soup/pi-coding-agent/downloads/file";
import { TempDir } from "@oh-my-soup/pi-utils";
import { asGlobalFetch } from "./helpers/fetch-mock";

function mockDownloadResponse(response: Response): void {
	vi.spyOn(globalThis, "fetch").mockImplementation(asGlobalFetch(() => response));
}

describe("tool asset downloads", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it("writes a completed response body to disk", async () => {
		using tempDir = TempDir.createSync("oms-tool-download-");
		const dest = tempDir.join("tool.bin");
		mockDownloadResponse(new Response("tool-bytes"));

		await downloadFile("https://example.test/tool.bin", dest);

		expect(await Bun.file(dest).text()).toBe("tool-bytes");
	});

	it("verifies the complete streamed download and rejects oversized or mismatched bytes", async () => {
		using tempDir = TempDir.createSync("oms-tool-integrity-");
		const dest = tempDir.join("tool.bin");
		const bytes = new TextEncoder().encode("verified-tool-bytes");
		const sha256 = Bun.CryptoHasher.hash("sha256", bytes, "hex");
		mockDownloadResponse(new Response(bytes));
		await downloadFile("https://example.test/tool.bin", dest, { integrity: { sha256, maxBytes: bytes.length } });
		expect(await Bun.file(dest).bytes()).toEqual(bytes);
		mockDownloadResponse(new Response(bytes));
		await expect(
			downloadFile("https://example.test/tool.bin", dest, { integrity: { sha256, maxBytes: bytes.length - 1 } }),
		).rejects.toThrow("exceeds");
		expect(await Bun.file(dest).exists()).toBe(false);
		mockDownloadResponse(new Response("different bytes"));
		await expect(
			downloadFile("https://example.test/tool.bin", dest, { integrity: { sha256, maxBytes: bytes.length } }),
		).rejects.toThrow("SHA256 mismatch");
		expect(await Bun.file(dest).exists()).toBe(false);
	});

	it("aborts a stalled response body and removes the partial file", async () => {
		using tempDir = TempDir.createSync("oms-tool-download-stall-");
		const dest = tempDir.join("tool.bin");
		const stalled = Promise.withResolvers<void>();
		const body = new ReadableStream<Uint8Array>({
			start(controller) {
				controller.enqueue(new TextEncoder().encode("partial"));
			},
			pull() {
				stalled.resolve();
			},
		});
		mockDownloadResponse(new Response(body));
		const controller = new AbortController();

		const download = downloadFile("https://example.test/tool.bin", dest, { signal: controller.signal });
		await stalled.promise;
		controller.abort(new DOMException("The operation timed out.", "TimeoutError"));

		await expect(download).rejects.toThrow("Download timed out: https://example.test/tool.bin");
		expect(await Bun.file(dest).exists()).toBe(false);
	});
});
