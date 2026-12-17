import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { $which, getToolsDir, isEnoent, logger, ptree, TempDir } from "@oh-my-soup/pi-utils";
import { type DownloadIntegrity, downloadFile, readBodyChunk } from "../downloads/file";
import { isMuslLinux } from "./platform";
import { extractTarGzArchive } from "./zip";

const LLVM_TOOLS_VERSION = "1.98.1";
const LLVM_TOOLS_DIST = "https://static.rust-lang.org/dist/2026-09-03";
// Official Rust 1.98.1 channel manifest and matching tar.gz.sha256 sidecars.
const LLVM_ASSETS: Readonly<Record<string, { sha256: string; maxBytes: number }>> = {
	"x86_64-unknown-linux-gnu": {
		sha256: "b2f9fe780c870b7615a493a2cb4a38eac319a226f2c611ecb143be492d29da69",
		maxBytes: 66_016_763,
	},
	"aarch64-unknown-linux-gnu": {
		sha256: "13dccef9bd9d86830533fb8880caa0c8e5486e7884f6e963b82859f342322f82",
		maxBytes: 51_036_626,
	},
	"x86_64-unknown-linux-musl": {
		sha256: "7181340c1b61e9433601b389510f80ffbdda2e4a0da03b6c49ddd4608d44f501",
		maxBytes: 187_144_702,
	},
	"aarch64-unknown-linux-musl": {
		sha256: "e69c0426089a78ed3a519a1f23219eab08ad3e2c85bd780c934816e4d3e0c65b",
		maxBytes: 183_285_850,
	},
	"x86_64-apple-darwin": {
		sha256: "0daa860666209a06024039824b0dbe6115d39b19bff7d23e013090c1759d178e",
		maxBytes: 43_717_668,
	},
	"aarch64-apple-darwin": {
		sha256: "5742de7a64f3140425716de60230793a33130bb845708da9bde077f30746b8b6",
		maxBytes: 42_281_992,
	},
	"x86_64-pc-windows-msvc": {
		sha256: "f06d6255eafdf753ae030713db6dff400f0950492db168b4d68041690f7a586b",
		maxBytes: 105_428_373,
	},
	"aarch64-pc-windows-msvc": {
		sha256: "a1d2669e56b8b1f9f659a36b5ebd2b9f4d65b73e3b0c10a50cabc4c2b292f7c2",
		maxBytes: 104_044_966,
	},
};

interface LlvmAsset extends DownloadIntegrity {
	triple: string;
	directory: string;
	rustlib: string;
	extension: string;
	sharedLlvm: boolean;
}

function llvmHostAsset(): LlvmAsset | null {
	const platform = os.platform();
	const architecture = os.arch();
	if (architecture !== "x64" && architecture !== "arm64") return null;
	const arch = architecture === "arm64" ? "aarch64" : "x86_64";
	let target: string;
	if (platform === "linux") {
		target = `unknown-linux-${isMuslLinux() ? "musl" : "gnu"}`;
	} else if (platform === "darwin") {
		const darwinMajor = Number.parseInt(os.release(), 10);
		if (!Number.isFinite(darwinMajor) || darwinMajor < 23) return null;
		target = "apple-darwin";
	} else if (platform === "win32") {
		target = "pc-windows-msvc";
	} else {
		return null;
	}
	const triple = `${arch}-${target}`;
	const pin = LLVM_ASSETS[triple];
	if (!pin) return null;
	return {
		...pin,
		triple,
		directory: `llvm-tools-${LLVM_TOOLS_VERSION}-${triple}`,
		rustlib: `lib/rustlib/${triple}`,
		extension: platform === "win32" ? ".exe" : "",
		sharedLlvm: target === "apple-darwin" || target === "unknown-linux-gnu",
	};
}

function llvmBinaryPath(tool: ToolName, asset: LlvmAsset): string {
	return `${asset.rustlib}/bin/llvm-${tool}${asset.extension}`;
}

function isLlvmBundleFile(file: string, asset: LlvmAsset): boolean {
	if (file === "LICENSE.TXT") return true;
	if (file === llvmBinaryPath("objdump", asset) || file === llvmBinaryPath("objcopy", asset)) return true;
	return (
		file.startsWith(`${asset.rustlib}/lib/`) &&
		file.split("/").every(part => /^[\w.+-]+$/.test(part) && part !== "." && part !== "..")
	);
}

interface LlvmManifest {
	sha256: string;
	files: { path: string; size: number }[];
}

/** A manifest is published with the directory, never before its runtime files. */
function managedLlvmPath(tool: ToolName, asset: LlvmAsset): string | null {
	const directory = path.join(getToolsDir(), asset.directory);
	try {
		const manifestPath = path.join(directory, "manifest.json");
		const stat = fs.lstatSync(manifestPath);
		if (!stat.isFile() || stat.size > 64 * 1024) return null;
		const manifest: unknown = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
		if (typeof manifest !== "object" || manifest === null || !("sha256" in manifest) || !("files" in manifest)) {
			return null;
		}
		if (manifest.sha256 !== asset.sha256 || !Array.isArray(manifest.files)) return null;
		const files = new Set<string>();
		let hasRuntime = false;
		for (const file of manifest.files as unknown[]) {
			if (
				typeof file !== "object" ||
				file === null ||
				!("path" in file) ||
				!("size" in file) ||
				typeof file.path !== "string" ||
				!isLlvmBundleFile(file.path, asset) ||
				typeof file.size !== "number" ||
				!Number.isSafeInteger(file.size) ||
				file.size <= 0 ||
				files.has(file.path)
			) {
				return null;
			}
			const entry = fs.lstatSync(path.join(directory, file.path));
			if (!entry.isFile() || entry.size !== file.size) return null;
			files.add(file.path);
			if (file.path.startsWith(`${asset.rustlib}/lib/`)) hasRuntime = true;
		}
		if (
			!files.has("LICENSE.TXT") ||
			!files.has(llvmBinaryPath("objdump", asset)) ||
			!files.has(llvmBinaryPath("objcopy", asset))
		)
			return null;
		if (asset.sharedLlvm && !hasRuntime) return null;
		return path.join(directory, llvmBinaryPath(tool, asset));
	} catch {
		return null;
	}
}

/** Probe the tools themselves, never an input binary, before advertising an install. */
async function verifyLlvmTools(executables: readonly string[], signal?: AbortSignal): Promise<void> {
	for (const executable of executables) {
		signal?.throwIfAborted();
		const probeSignal = ptree.combineSignals(signal, 10_000);
		using child = ptree.spawn([executable, "--version"], { signal: probeSignal });
		const reader = child.stdout.getReader();
		const exited = child.exitedCleanly;
		let bytes = 0;
		try {
			await Promise.all([
				exited,
				(async () => {
					while (true) {
						const chunk = await readBodyChunk(reader, probeSignal);
						if (chunk.done) break;
						bytes += chunk.value?.byteLength ?? 0;
						if (bytes > 64 * 1024) throw new Error("LLVM version probe exceeded its output limit");
					}
				})(),
			]);
		} catch (error) {
			throw new Error(
				`Cannot run ${path.basename(executable)}: ${error instanceof Error ? error.message : String(error)}`,
			);
		} finally {
			if (child.exitCode === null) child.kill();
			await exited.catch(() => {});
			await reader.cancel().catch(() => {});
		}
	}
}

async function downloadLlvmTools(tool: ToolName, signal?: AbortSignal): Promise<string> {
	signal?.throwIfAborted();
	const asset = llvmHostAsset();
	if (!asset) throw new Error(`Unsupported LLVM host: ${os.platform()}/${os.arch()} (macOS requires 14 or newer)`);
	const toolsDir = getToolsDir();
	await fs.promises.mkdir(toolsDir, { recursive: true });
	const staging = await TempDir.create(path.join(toolsDir, ".llvm-tools-"));
	const destination = path.join(toolsDir, asset.directory);
	const previous = staging.join("previous");
	let previousMoved = false;
	let published = false;
	try {
		const archive = `${asset.directory}.tar.gz`;
		const archivePath = staging.join(archive);
		await downloadFile(`${LLVM_TOOLS_DIST}/${archive}`, archivePath, { signal, integrity: asset });
		signal?.throwIfAborted();
		const prefix = `${asset.directory}/llvm-tools-preview/`;
		const license = `${asset.directory}/LICENSE.TXT`;
		const selected: string[] = [];
		await extractTarGzArchive(archivePath, staging.join("extracted"), {
			select: member => {
				if (member === license) {
					selected.push("LICENSE.TXT");
					return true;
				}
				if (!member.startsWith(prefix)) return false;
				const relative = member.slice(prefix.length);
				if (!isLlvmBundleFile(relative, asset)) return false;
				selected.push(relative);
				return true;
			},
			// Largest verified payload: 546,092,544 inflated bytes (musl x64),
			// 199,557,488-byte member and 201,312,730 selected bytes (GNU x64).
			maxArchiveBytes: 640 * 1024 * 1024,
			maxMemberBytes: 256 * 1024 * 1024,
			maxExtractedBytes: 256 * 1024 * 1024,
			signal,
		});
		const candidate = staging.join("extracted", asset.directory, "llvm-tools-preview");
		if (!selected.includes("LICENSE.TXT")) throw new Error("LLVM bundle is missing its license");
		await fs.promises.rename(
			staging.join("extracted", asset.directory, "LICENSE.TXT"),
			path.join(candidate, "LICENSE.TXT"),
		);
		const manifest: LlvmManifest = { sha256: asset.sha256, files: [] };
		for (const relative of selected) {
			signal?.throwIfAborted();
			const file = path.join(candidate, relative);
			const stat = await fs.promises.lstat(file);
			if (!stat.isFile() || stat.size <= 0) throw new Error(`Missing LLVM bundle file: ${relative}`);
			manifest.files.push({ path: relative, size: stat.size });
			if (!asset.extension && relative.startsWith(`${asset.rustlib}/bin/`)) {
				await fs.promises.chmod(file, 0o755);
			}
		}
		for (const binary of ["objdump", "objcopy"] as const) {
			if (!selected.includes(llvmBinaryPath(binary, asset)))
				throw new Error(`LLVM bundle is missing llvm-${binary}`);
		}
		if (asset.sharedLlvm && !selected.some(file => file.startsWith(`${asset.rustlib}/lib/`))) {
			throw new Error("LLVM bundle is missing its runtime libraries");
		}
		await verifyLlvmTools(
			[
				path.join(candidate, llvmBinaryPath("objdump", asset)),
				path.join(candidate, llvmBinaryPath("objcopy", asset)),
			],
			signal,
		);
		await Bun.write(path.join(candidate, "manifest.json"), JSON.stringify(manifest));
		signal?.throwIfAborted();
		try {
			await fs.promises.rename(destination, previous);
			previousMoved = true;
		} catch (error) {
			if (!isEnoent(error)) throw error;
		}
		try {
			signal?.throwIfAborted();
			await fs.promises.rename(candidate, destination);
			published = true;
		} catch (error) {
			if (previousMoved) {
				await fs.promises.rename(previous, destination);
				previousMoved = false;
			}
			throw error;
		}
		return path.join(destination, llvmBinaryPath(tool, asset));
	} finally {
		// If restoration itself failed, retain the previous installation for recovery.
		if (!previousMoved || published) await staging.remove();
	}
}

/** Executables of the managed LLVM inspection bundle. */
export type ToolName = "objdump" | "objcopy";

/** Resolve the managed LLVM executable first; outside `localOnly`, fall back to `llvm-<tool>` on PATH. */
export function getToolPath(tool: ToolName, options?: { localOnly?: boolean }): string | null {
	const asset = llvmHostAsset();
	const managed = asset ? managedLlvmPath(tool, asset) : null;
	return managed ?? (options?.localOnly ? null : $which(`llvm-${tool}`));
}

type EnsureToolOptions = {
	signal?: AbortSignal;
	silent?: boolean;
	localOnly?: boolean;
	notify?: (message: string) => void;
};

/**
 * Ensure the LLVM inspection tools are runnable, downloading the pinned bundle if necessary.
 * Returns the path to `tool`, or undefined if it is unavailable.
 */
export async function ensureTool(tool: ToolName, options?: EnsureToolOptions): Promise<string | undefined> {
	const { signal, silent = false, notify } = options ?? {};
	try {
		const existingPath = getToolPath(tool, options);
		const companionPath = getToolPath(tool === "objdump" ? "objcopy" : "objdump", options);
		if (existingPath && companionPath) {
			await verifyLlvmTools([existingPath, companionPath], signal);
			return existingPath;
		}
		notify?.("Downloading LLVM objdump and objcopy…");
		return await downloadLlvmTools(tool, signal);
	} catch (error) {
		const message = error instanceof Error ? error.message : String(error);
		notify?.(`LLVM inspection setup failed: ${message}`);
		if (!silent) logger.warn("Failed to install LLVM inspection tools", { error: message });
		return undefined;
	}
}
