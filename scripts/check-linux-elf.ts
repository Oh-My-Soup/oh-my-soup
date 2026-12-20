#!/usr/bin/env bun
/**
 * Pure-TypeScript ELF64 verifier for Linux native addons, helper binaries, and
 * standalone executables. Runs on any host OS with no external `readelf` tool.
 *
 * Enforces:
 * - Native addons (`addon`): single N-API export (`napi_register_module_v1`),
 *   glibc `DT_NEEDED` allowlist, max `GLIBC_*` version floor (default 2.17),
 *   and 64 KiB `PT_LOAD` alignment on aarch64.
 * - Transport helpers (`transport`) and standalone binaries (`binary`): max
 *   `GLIBC_*` version floor (default 2.28 for RHEL 8+) and 64 KiB `PT_LOAD`
 *   alignment on aarch64.
 *
 * Usage:
 *   bun scripts/check-linux-elf.ts --mode=addon [--max-glibc=2.17] <file>...
 *   bun scripts/check-linux-elf.ts --mode=transport [--max-glibc=2.28] <file>...
 *   bun scripts/check-linux-elf.ts --mode=binary [--max-glibc=2.28] <file>...
 */
import * as fs from "node:fs/promises";
import * as path from "node:path";

/**
 * Every library a glibc addon may need: those the glibc 2.17 floor keeps out of
 * `libc.so.6`, minus the libm and libutil functions
 * `crates/natives/src/bundled_libc.rs` links in.
 */
export const GLIBC_ADDON_NEEDED: ReadonlySet<string> = new Set([
	"libc.so.6",
	"libpthread.so.0",
	"libdl.so.2",
	"ld-linux-x86-64.so.2",
	"ld-linux-aarch64.so.1",
]);

/** The one symbol a Linux addon exports (`:exports_map` in `crates/natives/BUILD.bazel`). */
export const LINUX_ADDON_EXPORT = "napi_register_module_v1";

/** Default glibc floor for Bazel-built `pi_natives` glibc addons. */
export const DEFAULT_ADDON_MAX_GLIBC = "2.17";

/** Default glibc floor for RHEL 8+ standalone binaries and `agy-transport`. */
export const DEFAULT_RHEL8_MAX_GLIBC = "2.28";

/** ELF machine constant for 64-bit ARM (`EM_AARCH64`). */
export const EM_AARCH64 = 183;

/** RHEL 8/9 ARM64 kernels use 64 KiB pages; aarch64 `PT_LOAD` segments must align to this. */
export const AARCH64_PAGE_SIZE = 0x10000n;

const PT_LOAD = 1;
const SHT_DYNAMIC = 6;
const SHT_DYNSYM = 11;
const SHT_GNU_VERNEED = 0x6ffffffe;
const DT_NULL = 0n;
const DT_NEEDED = 1n;
const STB_LOCAL = 0;
const STV_DEFAULT = 0;
const STV_PROTECTED = 3;

/** One `PT_LOAD` program header entry from an ELF64 image. */
export interface ElfLoadSegment {
	offset: bigint;
	vaddr: bigint;
	filesz: bigint;
	memsz: bigint;
	align: bigint;
	flags: number;
}

/** One version requirement from `.gnu.version_r` (`SHT_GNU_VERNEED`). */
export interface ElfVersionRequirement {
	file: string;
	version: string;
}

/** What an ELF image takes from and offers to the dynamic loader, plus load layout. */
export interface LinuxElfInfo {
	/** ELF `e_machine` value (`62` = x86_64, `183` = aarch64). */
	machine: number;
	/** `DT_NEEDED` shared libraries. */
	needed: string[];
	/** Defined dynamic symbols other images can bind to. */
	exports: string[];
	/** Versioned symbol requirements from `SHT_GNU_VERNEED`. */
	versionRequirements: ElfVersionRequirement[];
	/** `PT_LOAD` segments from the program header table. */
	loadSegments: ElfLoadSegment[];
}

/** Verification policy applied to one ELF64 image. */
export interface LinuxElfPolicy {
	/** When set, reject any exported symbol outside this allowlist. */
	readonly allowedExports?: ReadonlySet<string>;
	/** When set and the image links `libc.so.6`, reject `DT_NEEDED` outside this allowlist. */
	readonly allowedGlibcNeeded?: ReadonlySet<string>;
	/** When set and the image links `libc.so.6`, reject any `GLIBC_<ver>` newer than this. */
	readonly maxGlibc?: string;
	/** When true (default), require 64 KiB `PT_LOAD` alignment on `EM_AARCH64` images. */
	readonly checkAarch64PageSize?: boolean;
}

export type VerifyMode = "addon" | "transport" | "binary";

/** Parse a dotted numeric version (`2.17`, `2.2.5`) into numeric components, or null. */
export function parseNumericVersion(version: string): number[] | null {
	if (!/^\d+(?:\.\d+)*$/.test(version)) return null;
	return version.split(".").map(part => Number.parseInt(part, 10));
}

/** Compare two dotted numeric versions (`< 0`, `0`, `> 0`). */
export function compareNumericVersions(left: string, right: string): number {
	const a = parseNumericVersion(left);
	const b = parseNumericVersion(right);
	if (!a || !b) {
		throw new Error(`Invalid numeric version comparison: "${left}" vs "${right}"`);
	}
	const len = Math.max(a.length, b.length);
	for (let index = 0; index < len; index++) {
		const diff = (a[index] ?? 0) - (b[index] ?? 0);
		if (diff !== 0) return diff;
	}
	return 0;
}

/** Read null-terminated Latin-1 C string from `buffer` at `offset`. */
function readCString(buffer: Buffer, offset: number): string {
	if (offset < 0 || offset >= buffer.length) return "";
	const end = buffer.indexOf(0, offset);
	return buffer.toString("latin1", offset, end === -1 ? buffer.length : end);
}

/** Read {@link LinuxElfInfo} from an ELF64 little-endian image; null for any other file. */
export async function inspectLinuxElf(file: string): Promise<LinuxElfInfo | null> {
	const handle = await fs.open(file, "r");
	try {
		const stat = await handle.stat();
		if (stat.size < 64) return null;

		const read = async (offset: number, length: number): Promise<Buffer> => {
			if (length <= 0) return Buffer.alloc(0);
			if (offset < 0 || offset + length > stat.size) {
				throw new Error(
					`${path.basename(file)}: truncated ELF table at offset 0x${offset.toString(16)} (${length} bytes)`,
				);
			}
			const bytes = Buffer.alloc(length);
			let filled = 0;
			while (filled < length) {
				const { bytesRead } = await handle.read(bytes, filled, length - filled, offset + filled);
				if (bytesRead === 0) break;
				filled += bytesRead;
			}
			if (filled < length) {
				throw new Error(`${path.basename(file)}: short read at offset 0x${offset.toString(16)}`);
			}
			return bytes;
		};

		const header = await read(0, 64);
		if (header.toString("latin1", 0, 4) !== "\x7fELF" || header[4] !== 2 || header[5] !== 1) return null;

		const machine = header.readUInt16LE(18);
		const phoff = Number(header.readBigUInt64LE(32));
		const shoff = Number(header.readBigUInt64LE(40));
		const phentsize = header.readUInt16LE(54);
		const phnum = header.readUInt16LE(56);
		const shentsize = header.readUInt16LE(58);
		const shnum = header.readUInt16LE(60);

		const info: LinuxElfInfo = {
			machine,
			needed: [],
			exports: [],
			versionRequirements: [],
			loadSegments: [],
		};

		if (phoff > 0 && phnum > 0 && phentsize >= 56) {
			const phdrs = await read(phoff, phentsize * phnum);
			for (let index = 0; index < phnum; index++) {
				const at = index * phentsize;
				if (phdrs.readUInt32LE(at) !== PT_LOAD) continue;
				info.loadSegments.push({
					flags: phdrs.readUInt32LE(at + 4),
					offset: phdrs.readBigUInt64LE(at + 8),
					vaddr: phdrs.readBigUInt64LE(at + 16),
					filesz: phdrs.readBigUInt64LE(at + 32),
					memsz: phdrs.readBigUInt64LE(at + 40),
					align: phdrs.readBigUInt64LE(at + 48),
				});
			}
		}

		if (shoff > 0 && shnum > 0 && shentsize >= 64) {
			const sections = await read(shoff, shentsize * shnum);
			const section = (index: number) => {
				const at = index * shentsize;
				return {
					type: sections.readUInt32LE(at + 4),
					offset: Number(sections.readBigUInt64LE(at + 24)),
					size: Number(sections.readBigUInt64LE(at + 32)),
					link: sections.readUInt32LE(at + 40),
				};
			};

			for (let index = 0; index < shnum; index++) {
				const table = section(index);
				if (table.type !== SHT_DYNAMIC && table.type !== SHT_DYNSYM && table.type !== SHT_GNU_VERNEED) {
					continue;
				}
				if (table.link >= shnum) continue;
				const strings = section(table.link);
				const [entries, names] = await Promise.all([
					read(table.offset, table.size),
					read(strings.offset, strings.size),
				]);

				if (table.type === SHT_DYNAMIC) {
					for (let at = 0; at + 16 <= entries.length; at += 16) {
						const tag = entries.readBigUInt64LE(at);
						if (tag === DT_NULL) break;
						if (tag === DT_NEEDED) info.needed.push(readCString(names, Number(entries.readBigUInt64LE(at + 8))));
					}
					continue;
				}

				if (table.type === SHT_DYNSYM) {
					// Elf64_Sym entries after the null symbol: st_name, st_info, st_other, st_shndx, …
					for (let at = 24; at + 24 <= entries.length; at += 24) {
						const visibility = entries.readUInt8(at + 5) & 3;
						if (
							entries.readUInt16LE(at + 6) !== 0 &&
							entries.readUInt8(at + 4) >> 4 !== STB_LOCAL &&
							(visibility === STV_DEFAULT || visibility === STV_PROTECTED)
						) {
							info.exports.push(readCString(names, entries.readUInt32LE(at)));
						}
					}
					continue;
				}

				// SHT_GNU_VERNEED: linked list of Elf64_Verneed, each pointing to vn_cnt Elf64_Vernaux entries.
				let vnAt = 0;
				const visitedVerneed = new Set<number>();
				while (vnAt + 16 <= entries.length && !visitedVerneed.has(vnAt)) {
					visitedVerneed.add(vnAt);
					const vnCnt = entries.readUInt16LE(vnAt + 2);
					const vnFile = readCString(names, entries.readUInt32LE(vnAt + 4));
					const vnAux = entries.readUInt32LE(vnAt + 8);
					const vnNext = entries.readUInt32LE(vnAt + 12);

					let auxAt = vnAt + vnAux;
					for (let auxIdx = 0; auxIdx < vnCnt && auxAt + 16 <= entries.length; auxIdx++) {
						const version = readCString(names, entries.readUInt32LE(auxAt + 8));
						if (version) info.versionRequirements.push({ file: vnFile, version });
						const vnaNext = entries.readUInt32LE(auxAt + 12);
						if (vnaNext === 0) break;
						auxAt += vnaNext;
					}

					if (vnNext === 0) break;
					vnAt += vnNext;
				}
			}
		}

		return info;
	} finally {
		await handle.close();
	}
}

/** Collect all unique `GLIBC_<version>` requirements sorted ascending by numeric version. */
export function collectGlibcVersions(info: LinuxElfInfo): string[] {
	const seen = new Set<string>();
	for (const req of info.versionRequirements) {
		if (!req.version.startsWith("GLIBC_")) continue;
		const numeric = req.version.slice("GLIBC_".length);
		if (parseNumericVersion(numeric)) seen.add(numeric);
	}
	return [...seen].sort(compareNumericVersions);
}

/** Return human-readable policy violation messages for `info`, or an empty list when compliant. */
export function evaluateLinuxElf(info: LinuxElfInfo, policy: LinuxElfPolicy): string[] {
	const problems: string[] = [];

	if (policy.allowedExports) {
		const disallowed = info.exports.filter(symbol => !policy.allowedExports?.has(symbol));
		if (disallowed.length > 0) {
			const expected = [...policy.allowedExports].join(", ");
			const sample = disallowed.slice(0, 3).join(", ");
			const suffix = disallowed.length > 3 ? ", …" : "";
			problems.push(
				`exports ${disallowed.length} symbol(s) beside ${expected} (${sample}${suffix}): ` +
					"the link did not apply :exports_map from crates/natives/BUILD.bazel",
			);
		}
	}

	const linksGlibc = info.needed.includes("libc.so.6");
	if (linksGlibc && policy.allowedGlibcNeeded) {
		const extraNeeded = info.needed.filter(library => !policy.allowedGlibcNeeded?.has(library));
		if (extraNeeded.length > 0) {
			problems.push(
				`needs ${extraNeeded.join(", ")}: define the functions it imports from there in ` +
					"crates/natives/src/bundled_libc.rs (`llvm-readelf --dyn-syms` lists them)",
			);
		}
	}

	if (linksGlibc && policy.maxGlibc) {
		const versions = collectGlibcVersions(info);
		const exceeded = versions.filter(version => compareNumericVersions(version, policy.maxGlibc!) > 0);
		if (exceeded.length > 0) {
			problems.push(
				`requires GLIBC versions above ${policy.maxGlibc}: ${exceeded.map(v => `GLIBC_${v}`).join(", ")}`,
			);
		}
	}

	if ((policy.checkAarch64PageSize ?? true) && info.machine === EM_AARCH64) {
		for (let index = 0; index < info.loadSegments.length; index++) {
			const seg = info.loadSegments[index];
			if (seg.align < AARCH64_PAGE_SIZE) {
				problems.push(
					`aarch64 PT_LOAD[${index}] has p_align 0x${seg.align.toString(16)} < 0x${AARCH64_PAGE_SIZE.toString(16)} ` +
						"(breaks 64 KiB page kernels such as RHEL 8/9 ARM64)",
				);
				break;
			}
			if (seg.offset % AARCH64_PAGE_SIZE !== seg.vaddr % AARCH64_PAGE_SIZE) {
				problems.push(
					`aarch64 PT_LOAD[${index}] offset 0x${seg.offset.toString(16)} and vaddr 0x${seg.vaddr.toString(16)} ` +
						`are not congruent mod 0x${AARCH64_PAGE_SIZE.toString(16)} (breaks 64 KiB page kernels)`,
				);
				break;
			}
		}
	}

	return problems;
}

/** Build the default verification policy for a named artifact kind. */
export function policyForMode(mode: VerifyMode, maxGlibcOverride?: string): LinuxElfPolicy {
	switch (mode) {
		case "addon":
			return {
				allowedExports: new Set([LINUX_ADDON_EXPORT]),
				allowedGlibcNeeded: GLIBC_ADDON_NEEDED,
				maxGlibc: maxGlibcOverride ?? DEFAULT_ADDON_MAX_GLIBC,
				checkAarch64PageSize: true,
			};
		case "transport":
		case "binary":
			return {
				maxGlibc: maxGlibcOverride ?? DEFAULT_RHEL8_MAX_GLIBC,
				checkAarch64PageSize: true,
			};
	}
}

/**
 * Verify one file against `policy`. Non-ELF images (Mach-O, PE) are skipped
 * untouched so callers can run this uniformly across target matrices.
 */
export async function verifyLinuxElf(file: string, policy: LinuxElfPolicy): Promise<LinuxElfInfo | null> {
	const info = await inspectLinuxElf(file);
	if (!info) return null;
	const problems = evaluateLinuxElf(info, policy);
	if (problems.length > 0) {
		throw new Error(`Linux ELF verification failed for ${path.basename(file)}: ${problems.join("; ")}`);
	}
	return info;
}

/**
 * Reject a Linux addon that exports anything beside its N-API entry point,
 * needs a glibc library outside {@link GLIBC_ADDON_NEEDED}, requires a GLIBC
 * version newer than 2.17, or breaks aarch64 64 KiB page alignment.
 */
export async function verifyLinuxAddon(file: string): Promise<void> {
	await verifyLinuxElf(file, policyForMode("addon"));
}

function parseCliArgs(argv: string[]): { mode: VerifyMode; maxGlibc?: string; files: string[] } {
	let mode: VerifyMode = "binary";
	let maxGlibc: string | undefined;
	const files: string[] = [];

	for (let index = 0; index < argv.length; index++) {
		const arg = argv[index];
		if (arg === "--mode") {
			const value = argv[++index];
			if (value !== "addon" && value !== "transport" && value !== "binary") {
				throw new Error(`Invalid --mode "${value ?? ""}" (expected addon, transport, or binary)`);
			}
			mode = value;
		} else if (arg.startsWith("--mode=")) {
			const value = arg.slice("--mode=".length);
			if (value !== "addon" && value !== "transport" && value !== "binary") {
				throw new Error(`Invalid --mode "${value}" (expected addon, transport, or binary)`);
			}
			mode = value;
		} else if (arg === "--max-glibc") {
			maxGlibc = argv[++index];
		} else if (arg.startsWith("--max-glibc=")) {
			maxGlibc = arg.slice("--max-glibc=".length);
		} else if (arg === "--help" || arg === "-h") {
			console.log(
				"Usage: bun scripts/check-linux-elf.ts [--mode=addon|transport|binary] [--max-glibc=2.17|2.28] <file>...",
			);
			process.exit(0);
		} else if (arg.startsWith("-")) {
			throw new Error(`Unknown option: ${arg}`);
		} else {
			files.push(arg);
		}
	}

	if (maxGlibc && !parseNumericVersion(maxGlibc)) {
		throw new Error(`Invalid --max-glibc version "${maxGlibc}"`);
	}
	if (files.length === 0) {
		throw new Error("Expected at least one file path to verify");
	}
	return { mode, maxGlibc, files };
}

if (import.meta.main) {
	try {
		const { mode, maxGlibc, files } = parseCliArgs(process.argv.slice(2));
		const policy = policyForMode(mode, maxGlibc);
		for (const file of files) {
			const info = await verifyLinuxElf(file, policy);
			if (!info) {
				console.log(`check-linux-elf: skipped non-ELF ${file}`);
				continue;
			}
			const glibcVersions = collectGlibcVersions(info);
			const maxFound = glibcVersions.at(-1) ?? "none";
			const arch =
				info.machine === EM_AARCH64 ? "aarch64" : info.machine === 62 ? "x86_64" : `machine=${info.machine}`;
			console.log(
				`check-linux-elf: ok ${path.basename(file)} (${arch}, max GLIBC=${maxFound}, DT_NEEDED=[${info.needed.join(", ")}])`,
			);
		}
	} catch (error) {
		console.error(error instanceof Error ? error.message : String(error));
		process.exit(1);
	}
}
