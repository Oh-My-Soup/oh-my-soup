import { dlopen, type Pointer, toBuffer } from "bun:ffi";
import { preloadDxc } from "./slang-dxc";
import { type Kernel, kernels } from "./slang-plan";

// SlangCompileTarget and SlangSourceLanguage from slang.h.
const targets = { ptx: 18, spirv: 6, wgsl: 28, dxil: 10 } as const;
const SLANG_SOURCE_LANGUAGE_SLANG = 1;

export function compileSlang(library: string, source: string, target: keyof typeof targets): Record<Kernel, Uint8Array>;
export function compileSlang<K extends string>(
	library: string,
	source: string,
	target: keyof typeof targets,
	entryPoints: readonly K[],
): Record<K, Uint8Array>;
export function compileSlang(
	library: string,
	source: string,
	target: keyof typeof targets,
	entryPoints: readonly string[] = kernels,
): Record<string, Uint8Array> {
	using dxc = target === "dxil" ? new DisposableStack() : undefined;
	if (dxc) preloadDxc(dxc, library);
	const compiler = dlopen(library, {
		spCreateSession: { args: ["cstring"], returns: "ptr" },
		spDestroySession: { args: ["ptr"], returns: "void" },
		spCreateCompileRequest: { args: ["ptr"], returns: "ptr" },
		spDestroyCompileRequest: { args: ["ptr"], returns: "void" },
		spSetDumpIntermediates: { args: ["ptr", "i32"], returns: "void" },
		spSetOutputContainerFormat: { args: ["ptr", "i32"], returns: "void" },
		spSetCodeGenTarget: { args: ["ptr", "i32"], returns: "void" },
		spFindProfile: { args: ["ptr", "cstring"], returns: "u32" },
		spSetTargetProfile: { args: ["ptr", "i32", "u32"], returns: "void" },
		spAddTranslationUnit: { args: ["ptr", "i32", "cstring"], returns: "i32" },
		spAddTranslationUnitSourceString: { args: ["ptr", "i32", "cstring", "cstring"], returns: "void" },
		spCompile: { args: ["ptr"], returns: "i32" },
		spGetDiagnosticOutput: { args: ["ptr"], returns: "cstring" },
		spGetEntryPointCode: { args: ["ptr", "i32", "buffer"], returns: "ptr" },
	});
	const api = compiler.symbols;
	let session: Pointer | bigint | null = null;
	let request: Pointer | bigint | null = null;
	try {
		session = api.spCreateSession(null);
		if (!session) throw new Error("Slang could not create a session");
		request = api.spCreateCompileRequest(session);
		if (!request) throw new Error("Slang could not create a compile request");
		const failure = (reason: string) => {
			const diagnostics = api.spGetDiagnosticOutput(request)?.trim();
			return new Error(`Slang ${target}: ${reason}${diagnostics ? `\n${diagnostics}` : ""}`);
		};

		api.spSetDumpIntermediates(request, 0);
		api.spSetOutputContainerFormat(request, 0); // SLANG_CONTAINER_FORMAT_NONE
		api.spSetCodeGenTarget(request, targets[target]);
		if (target === "dxil") {
			const profile = api.spFindProfile(session, "sm_6_2");
			if (!profile) throw failure("shader model 6.2 is unavailable");
			api.spSetTargetProfile(request, 0, profile);
		}
		const unit = api.spAddTranslationUnit(request, SLANG_SOURCE_LANGUAGE_SLANG, null);
		if (unit < 0) throw failure(`could not add translation unit (${unit})`);
		api.spAddTranslationUnitSourceString(request, unit, "encoder.slang", source);
		const status = api.spCompile(request);
		if (status < 0) throw failure(`compilation failed (${status})`);

		// Slang enumerates shader entry points in source order and owns their bytes until request destruction.
		const code: Record<string, Uint8Array> = Object.create(null);
		const size = new BigUint64Array(1);
		for (const [index, kernel] of entryPoints.entries()) {
			const pointer = api.spGetEntryPointCode(request, index, size);
			const length = Number(size[0]);
			if (!pointer || !length) throw failure(`no code for ${kernel}`);
			const bytes = toBuffer(pointer, 0, length);
			const terminate = target === "ptx" && bytes[length - 1] !== 0;
			const copy = new Uint8Array(terminate ? length + 1 : length);
			copy.set(bytes);
			code[kernel] = copy;
		}
		return code;
	} finally {
		if (request) api.spDestroyCompileRequest(request);
		if (session) api.spDestroySession(session);
		compiler.close();
	}
}
