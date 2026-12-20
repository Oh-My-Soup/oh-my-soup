/**
 * Verifies the ELF64 portability contract enforced on shipped Linux addons,
 * transport helpers, and standalone binaries:
 * - Addons may not leak extra `DT_NEEDED` libraries (e.g. `libm.so.6`),
 *   extra exported symbols, or `GLIBC_*` requirements newer than 2.17.
 * - Transport helpers and standalone binaries may not require `GLIBC_*` newer
 *   than 2.28 (RHEL 8 floor).
 * - AArch64 images must keep 64 KiB `PT_LOAD` alignment and offset/vaddr
 *   congruence so RHEL 8/9 64 KiB-page ARM64 kernels can map them.
 */
import { afterEach, describe, expect, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import {
	AARCH64_PAGE_SIZE,
	collectGlibcVersions,
	EM_AARCH64,
	inspectLinuxElf,
	LINUX_ADDON_EXPORT,
	policyForMode,
	verifyLinuxAddon,
	verifyLinuxElf,
} from "./check-linux-elf";

const tempDirs: string[] = [];

afterEach(async () => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop();
		if (dir) await fs.rm(dir, { recursive: true, force: true });
	}
});

async function makeTempDir(): Promise<string> {
	const dir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-elf-check-"));
	tempDirs.push(dir);
	return dir;
}

interface SyntheticElfOptions {
	machine?: number;
	needed?: string[];
	exports?: string[];
	verneed?: Array<{ file: string; versions: string[] }>;
	loadSegments?: Array<{ offset: bigint; vaddr: bigint; align: bigint }>;
}

/**
 * Construct a minimal, structurally valid ELF64 little-endian binary containing
 * program headers, `.dynstr`, `.dynamic`, `.dynsym`, and `.gnu.version_r`.
 */
function buildSyntheticElf(options: SyntheticElfOptions): Buffer {
	const machine = options.machine ?? 62;
	const needed = options.needed ?? [];
	const exports = options.exports ?? [];
	const verneed = options.verneed ?? [];
	const loadSegments = options.loadSegments ?? [];

	// Build .dynstr table.
	const stringOffsets = new Map<string, number>();
	const chunks: Buffer[] = [Buffer.from([0])];
	let strLen = 1;
	const intern = (value: string): number => {
		const existing = stringOffsets.get(value);
		if (existing !== undefined) return existing;
		const offset = strLen;
		const buf = Buffer.from(`${value}\0`, "latin1");
		chunks.push(buf);
		strLen += buf.length;
		stringOffsets.set(value, offset);
		return offset;
	};
	for (const lib of needed) intern(lib);
	for (const sym of exports) intern(sym);
	for (const entry of verneed) {
		intern(entry.file);
		for (const version of entry.versions) intern(version);
	}
	const dynstr = Buffer.concat(chunks);

	// .dynamic: DT_NEEDED entries + DT_NULL terminator (16 bytes each).
	const dynamic = Buffer.alloc((needed.length + 1) * 16);
	for (let index = 0; index < needed.length; index++) {
		dynamic.writeBigUInt64LE(1n, index * 16);
		dynamic.writeBigUInt64LE(BigInt(intern(needed[index])), index * 16 + 8);
	}

	// .dynsym: null symbol + exported global default-visibility defined symbols (24 bytes each).
	const dynsym = Buffer.alloc((exports.length + 1) * 24);
	for (let index = 0; index < exports.length; index++) {
		const at = (index + 1) * 24;
		dynsym.writeUInt32LE(intern(exports[index]), at);
		dynsym.writeUInt8(0x12, at + 4); // STB_GLOBAL | STT_FUNC
		dynsym.writeUInt8(0, at + 5); // STV_DEFAULT
		dynsym.writeUInt16LE(1, at + 6); // defined in section 1
	}

	// .gnu.version_r: Elf64_Verneed (16 bytes) followed by Elf64_Vernaux (16 bytes each).
	const verneedParts: Buffer[] = [];
	for (let index = 0; index < verneed.length; index++) {
		const entry = verneed[index];
		const entrySize = (1 + entry.versions.length) * 16;
		const buf = Buffer.alloc(entrySize);
		buf.writeUInt16LE(1, 0); // vn_version
		buf.writeUInt16LE(entry.versions.length, 2); // vn_cnt
		buf.writeUInt32LE(intern(entry.file), 4); // vn_file
		buf.writeUInt32LE(entry.versions.length > 0 ? 16 : 0, 8); // vn_aux
		buf.writeUInt32LE(index + 1 < verneed.length ? entrySize : 0, 12); // vn_next
		for (let auxIdx = 0; auxIdx < entry.versions.length; auxIdx++) {
			const at = (1 + auxIdx) * 16;
			buf.writeUInt32LE(intern(entry.versions[auxIdx]), at + 8); // vna_name
			buf.writeUInt32LE(auxIdx + 1 < entry.versions.length ? 16 : 0, at + 12); // vna_next
		}
		verneedParts.push(buf);
	}
	const verneedBuf = Buffer.concat(verneedParts);

	const ehdrSize = 64;
	const phEntSize = 56;
	const phOff = loadSegments.length > 0 ? ehdrSize : 0;
	const phTableSize = loadSegments.length * phEntSize;

	const dynstrOff = ehdrSize + phTableSize;
	const dynamicOff = dynstrOff + dynstr.length;
	const dynsymOff = dynamicOff + dynamic.length;
	const verneedOff = dynsymOff + dynsym.length;
	const shOff = verneedOff + verneedBuf.length;

	// Section table: 0=NULL, 1=.dynstr (SHT_STRTAB=3), 2=.dynamic (6), 3=.dynsym (11), 4=.gnu.version_r (0x6ffffffe).
	const shEntSize = 64;
	const shNum = 5;
	const shdrs = Buffer.alloc(shNum * shEntSize);
	const writeShdr = (index: number, type: number, offset: number, size: number, link: number) => {
		const at = index * shEntSize;
		shdrs.writeUInt32LE(type, at + 4);
		shdrs.writeBigUInt64LE(BigInt(offset), at + 24);
		shdrs.writeBigUInt64LE(BigInt(size), at + 32);
		shdrs.writeUInt32LE(link, at + 40);
	};
	writeShdr(1, 3, dynstrOff, dynstr.length, 0);
	writeShdr(2, 6, dynamicOff, dynamic.length, 1);
	writeShdr(3, 11, dynsymOff, dynsym.length, 1);
	writeShdr(4, 0x6ffffffe, verneedOff, verneedBuf.length, 1);

	const phdrs = Buffer.alloc(phTableSize);
	for (let index = 0; index < loadSegments.length; index++) {
		const seg = loadSegments[index];
		const at = index * phEntSize;
		phdrs.writeUInt32LE(1, at); // PT_LOAD
		phdrs.writeUInt32LE(5, at + 4); // PF_R | PF_X
		phdrs.writeBigUInt64LE(seg.offset, at + 8);
		phdrs.writeBigUInt64LE(seg.vaddr, at + 16);
		phdrs.writeBigUInt64LE(seg.vaddr, at + 24);
		phdrs.writeBigUInt64LE(0x1000n, at + 32);
		phdrs.writeBigUInt64LE(0x1000n, at + 40);
		phdrs.writeBigUInt64LE(seg.align, at + 48);
	}

	const ehdr = Buffer.alloc(ehdrSize);
	ehdr.write("\x7fELF", 0, "latin1");
	ehdr[4] = 2; // ELFCLASS64
	ehdr[5] = 1; // ELFDATA2LSB
	ehdr[6] = 1; // EV_CURRENT
	ehdr.writeUInt16LE(3, 16); // ET_DYN
	ehdr.writeUInt16LE(machine, 18);
	ehdr.writeUInt32LE(1, 20); // EV_CURRENT
	ehdr.writeBigUInt64LE(BigInt(phOff), 32);
	ehdr.writeBigUInt64LE(BigInt(shOff), 40);
	ehdr.writeUInt16LE(ehdrSize, 52);
	ehdr.writeUInt16LE(phEntSize, 54);
	ehdr.writeUInt16LE(loadSegments.length, 56);
	ehdr.writeUInt16LE(shEntSize, 58);
	ehdr.writeUInt16LE(shNum, 60);

	return Buffer.concat([ehdr, phdrs, dynstr, dynamic, dynsym, verneedBuf, shdrs]);
}

describe("check-linux-elf", () => {
	test("accepts a compliant glibc 2.17 aarch64 native addon with 64 KiB PT_LOAD alignment", async () => {
		const dir = await makeTempDir();
		const addon = path.join(dir, "pi_natives.linux-arm64.node");
		await Bun.write(
			addon,
			buildSyntheticElf({
				machine: EM_AARCH64,
				needed: ["libc.so.6", "libpthread.so.0", "libdl.so.2", "ld-linux-aarch64.so.1"],
				exports: [LINUX_ADDON_EXPORT],
				verneed: [{ file: "libc.so.6", versions: ["GLIBC_2.17"] }],
				loadSegments: [
					{ offset: 0x0n, vaddr: 0x0n, align: AARCH64_PAGE_SIZE },
					{ offset: 0x10500n, vaddr: 0x20500n, align: AARCH64_PAGE_SIZE },
				],
			}),
		);

		await expect(verifyLinuxAddon(addon)).resolves.toBeUndefined();
		const info = await inspectLinuxElf(addon);
		expect(info).not.toBeNull();
		expect(collectGlibcVersions(info!)).toEqual(["2.17"]);
	});

	test("rejects a native addon leaking libm.so.6, extra exports, or GLIBC symbols above 2.17", async () => {
		const dir = await makeTempDir();
		const addon = path.join(dir, "pi_natives.linux-x64.node");
		await Bun.write(
			addon,
			buildSyntheticElf({
				needed: ["libc.so.6", "libm.so.6"],
				exports: [LINUX_ADDON_EXPORT, "exp2f"],
				verneed: [{ file: "libc.so.6", versions: ["GLIBC_2.2.5", "GLIBC_2.28"] }],
			}),
		);

		await expect(verifyLinuxAddon(addon)).rejects.toThrow(
			/exports 1 symbol\(s\) beside napi_register_module_v1.*needs libm\.so\.6.*requires GLIBC versions above 2\.17: GLIBC_2\.28/,
		);
	});

	test("enforces the RHEL 8 (GLIBC 2.28) ceiling on transport helpers while allowing musl binaries", async () => {
		const dir = await makeTempDir();
		const rhel8Transport = path.join(dir, "agy-transport-rhel8");
		const ubuntuTransport = path.join(dir, "agy-transport-ubuntu");
		const muslTransport = path.join(dir, "agy-transport-musl");

		await Bun.write(
			rhel8Transport,
			buildSyntheticElf({
				needed: ["libc.so.6", "libstdc++.so.6"],
				verneed: [{ file: "libc.so.6", versions: ["GLIBC_2.17", "GLIBC_2.28"] }],
			}),
		);
		await Bun.write(
			ubuntuTransport,
			buildSyntheticElf({
				needed: ["libc.so.6"],
				verneed: [{ file: "libc.so.6", versions: ["GLIBC_2.28", "GLIBC_2.34"] }],
			}),
		);
		await Bun.write(
			muslTransport,
			buildSyntheticElf({
				needed: ["libc.musl-x86_64.so.1"],
			}),
		);

		await expect(verifyLinuxElf(rhel8Transport, policyForMode("transport"))).resolves.not.toBeNull();
		await expect(verifyLinuxElf(ubuntuTransport, policyForMode("transport"))).rejects.toThrow(
			/requires GLIBC versions above 2\.28: GLIBC_2\.34/,
		);
		await expect(verifyLinuxElf(muslTransport, policyForMode("transport"))).resolves.not.toBeNull();
	});

	test("rejects aarch64 binaries whose PT_LOAD alignment or congruence breaks 64 KiB kernels", async () => {
		const dir = await makeTempDir();
		const lowAlign = path.join(dir, "oms-low-align");
		const badCongruence = path.join(dir, "oms-bad-congruence");

		await Bun.write(
			lowAlign,
			buildSyntheticElf({
				machine: EM_AARCH64,
				needed: ["libc.so.6"],
				loadSegments: [{ offset: 0x0n, vaddr: 0x0n, align: 0x1000n }],
			}),
		);
		await Bun.write(
			badCongruence,
			buildSyntheticElf({
				machine: EM_AARCH64,
				needed: ["libc.so.6"],
				loadSegments: [{ offset: 0x1000n, vaddr: 0x2000n, align: AARCH64_PAGE_SIZE }],
			}),
		);

		await expect(verifyLinuxElf(lowAlign, policyForMode("binary"))).rejects.toThrow(/p_align 0x1000 < 0x10000/);
		await expect(verifyLinuxElf(badCongruence, policyForMode("binary"))).rejects.toThrow(/not congruent mod 0x10000/);
	});

	test("skips non-ELF binaries without error", async () => {
		const dir = await makeTempDir();
		const macho = path.join(dir, "oms-darwin-arm64");
		await Bun.write(macho, Buffer.from([0xcf, 0xfa, 0xed, 0xfe, 0x00, 0x00, 0x00, 0x00]));

		expect(await inspectLinuxElf(macho)).toBeNull();
		expect(await verifyLinuxElf(macho, policyForMode("binary"))).toBeNull();
	});
});
