import * as path from "node:path";
// Deep import: the pi-utils barrel loads the host native addon, which is
// absent on cross-compiling release runners.
import { APP_NAME, USER_AGENT, VERSION } from "@oh-my-soup/pi-utils/dirs";
import { $ } from "bun";
import { detectHostMusl } from "../../../scripts/host-detect";
import { embeddedAgyTransportFiles } from "../../ai/scripts/embed-agy-transport";
import { embeddedAddonFiles, type NativeEmbedTarget } from "../../natives/scripts/embed-native";
import { author } from "../package.json" with { type: "json" };
import { camoufoxAssetsPlugin } from "./camoufox-assets-plugin";
import { embeddedRelayExtensionFiles } from "./embed-relay-extension";
import { buildDocsIndexPayload } from "./generate-docs-index";
import { createJsonParsePlugin } from "./json-parse-plugin";
import { createLegacyPiVirtualModulePlugin } from "./legacy-pi-virtual-module";
import { brandWindowsExecutable, type WindowsBranding } from "./windows-branding";

/** Inputs shared by local and release coding-agent binary builds. */
export interface CodingAgentCompileOptions {
	/** Absolute repository root used for package resolution. */
	readonly repoRoot: string;
	/** Absolute CLI entrypoint. */
	readonly entrypoint: string;
	/** Absolute standalone executable output path. */
	readonly outfile: string;
	/**
	 * Native addon target embedded for the runtime loader to extract; `null`
	 * compiles without one (probe builds that never load the addon).
	 */
	readonly native: NativeEmbedTarget | null;
	/** Optional cross-compilation runtime target. */
	readonly target?: Bun.Build.CompileTarget;
	/** Optional unmodified Bun executable used as the standalone runtime template. */
	readonly executablePath?: string;
	/** Explicit AOT override; defaults to false (AOT is opt-in). */
	readonly aot?: boolean;
	/** Disable Bun's built-in Darwin signing before the caller re-signs. */
	readonly skipBuiltinCodesign?: boolean;
}

/** Host identity used to decide whether a Bun compile target can build natively with AOT. */
export interface CompileHostInfo {
	readonly platform: string;
	readonly arch: string;
	readonly musl: boolean;
}

/**
 * Whether `target` matches the running host's OS, architecture, and Linux libc
 * so Bun AOT (`--aot --trim`) can compile it natively without cross-compilation.
 */
export function isNativeCompileTarget(
	target: Bun.Build.CompileTarget | undefined,
	host: CompileHostInfo = { platform: process.platform, arch: process.arch, musl: detectHostMusl() },
): boolean {
	if (!target) return true;
	if (host.platform === "linux") {
		if (host.arch === "x64") {
			return host.musl
				? target === "bun-linux-x64-musl" ||
						target === "bun-linux-x64-baseline-musl" ||
						target === "bun-linux-x64-modern-musl"
				: target === "bun-linux-x64" || target === "bun-linux-x64-baseline" || target === "bun-linux-x64-modern";
		}
		if (host.arch === "arm64") {
			return host.musl ? target === "bun-linux-arm64-musl" : target === "bun-linux-arm64";
		}
		return false;
	}
	if (host.platform === "darwin") {
		if (host.arch === "arm64") return target === "bun-darwin-arm64";
		if (host.arch === "x64") return target === "bun-darwin-x64";
		return false;
	}
	if (host.platform === "win32") {
		if (host.arch === "arm64") return target === "bun-windows-arm64";
		if (host.arch === "x64") return target === "bun-windows-x64";
		return false;
	}
	return false;
}

/**
 * Resolve whether AOT compilation should be enabled. Disabled by default so
 * local and release builds ship the standard standalone executable unless the
 * caller explicitly opts in with `aot: true`.
 */
export function resolveAotEnabled(options: Pick<CodingAgentCompileOptions, "aot">): boolean {
	return options.aot === true;
}

/** oms's Windows executable identity, stamped over Bun's. */
const OMS_WINDOWS_BRANDING: WindowsBranding = {
	name: APP_NAME,
	icon: path.join(import.meta.dir, "..", "assets", "oms.ico"),
	title: "OMS",
	publisher: author.name,
	version: VERSION,
	// Task Manager uses the executable description, not the shared console title.
	description: "OMS",
	copyright: `Copyright (c) ${author.name}`,
};

/**
 * Compile the coding-agent executable with its legacy Pi compatibility module
 * graph supplied by an in-memory build plugin rather than generated files.
 * Windows executables get oms's icon and version resources in place of Bun's.
 */
export async function compileCodingAgent(options: CodingAgentCompileOptions): Promise<void> {
	// Bun AOT is disabled by default (opt-in via `aot: true`). When opted in,
	// it embeds the running host runtime and cannot cross-compile or use a
	// custom runtime template.
	const nativeTarget = isNativeCompileTarget(options.target);
	const aot = resolveAotEnabled(options);
	if (aot && options.executablePath) {
		throw new Error("Bun AOT builds cannot use a custom executablePath template.");
	}
	if (aot && !nativeTarget) {
		throw new Error(
			`Bun AOT cannot cross-compile ${options.target ?? "unknown target"} from ${process.platform}-${process.arch}.`,
		);
	}
	if (aot) {
		// Older Bun versions silently ignore unknown Bun.build options.
		const help = await $`${process.execPath} build --help`.text();
		if (!help.includes("--aot ") || !help.includes("--trim ")) {
			throw new Error("Upgrade Bun to a version supporting both --aot and --trim to build OMS with AOT.");
		}
	}

	const previousCodesignSetting = Bun.env.BUN_NO_CODESIGN_MACHO_BINARY;
	if (options.skipBuiltinCodesign) {
		Bun.env.BUN_NO_CODESIGN_MACHO_BINARY = "1";
	}
	try {
		const [nativeFiles, agyFiles] = options.native
			? await Promise.all([
					embeddedAddonFiles(options.native),
					embeddedAgyTransportFiles(options.native, options.target),
				])
			: [{}, {}];
		const relayExtensionFiles = await embeddedRelayExtensionFiles();
		const windows = options.target ? options.target.startsWith("bun-windows-") : process.platform === "win32";
		const output = await Bun.build({
			entrypoints: [options.entrypoint],
			root: options.repoRoot,
			...(aot ? { conditions: ["production"], deprecatedNamespaceObjectSetters: false } : {}),
			files: { ...nativeFiles, ...agyFiles, ...relayExtensionFiles },
			define: {
				...(aot
					? {
							"process.env.NODE_ENV": JSON.stringify("production"),
							"process.env.PI_AOT": JSON.stringify("true"),
						}
					: {}),
				"process.env.PI_COMPILED": JSON.stringify("true"),
				"process.env.PI_DOCS_EMBED": JSON.stringify((await buildDocsIndexPayload()).payload),
			},
			// Bun bytecode lowers to CJS and breaks import.meta in the compatibility bundle.
			format: "esm",
			splitting: true,
			// The legacy Pi registry lazily imports every exported module, so side-effect-only
			// modules (e.g. tui `painters/input.ts` and `widgets/input.ts`) become facade chunks
			// holding only identical imports of shared chunks: same content, same hash. Mirror
			// each source path so same-named modules in different directories never collide.
			naming: { chunk: "chunks/[dir]/[name]-[hash].[ext]" },
			bytecode: false,
			// Bun 1.4 identifier minification produced platform-specific TUI crashes and ignored input
			// in cross-target release binaries. AOT requires its full minifier; JIT releases do not.
			minify: {
				identifiers: aot,
				syntax: aot,
				whitespace: aot,
				keepNames: true,
			},
			plugins: [
				// AOT type-checks the plugin's generated JS as JSON instead of the original asset.
				...(aot ? [] : [createJsonParsePlugin()]),
				camoufoxAssetsPlugin,
				await createLegacyPiVirtualModulePlugin(),
			],
			compile: {
				// Trim unused runtime APIs, but retain disk imports for extensions and function
				// source for browser callbacks serialized with Function.prototype.toString().
				...(aot ? { aot: true, trim: true, allowCodeFromDisk: true } : {}),
				// Bun's process-wide fetch User-Agent default. Any explicit
				// provider fingerprint (Anthropic/Codex OAuth) still wins.
				execArgv: [...(aot ? ["--smol"] : []), `--user-agent=${USER_AGENT}`],
				...(options.executablePath
					? { executablePath: options.executablePath }
					: !aot && options.target
						? { target: options.target }
						: {}),
				outfile: options.outfile,
				autoloadBunfig: false,
				autoloadDotenv: false,
				autoloadTsconfig: false,
				autoloadPackageJson: false,
			},
			throw: false,
		});
		if (!output.success) {
			const lines = output.logs.map(log => {
				const where = log.position ? ` (${log.position.file}:${log.position.line})` : "";
				return `${log.level}: ${log.message}${where}`;
			});
			throw new Error(`Coding-agent binary bundle failed:\n${lines.join("\n")}`);
		}
		// Bun applies `compile.windows` only on a Windows host; this stamps cross-compiled release binaries too.
		if (windows) {
			await brandWindowsExecutable(output.outputs[0].path, OMS_WINDOWS_BRANDING);
		}
	} finally {
		if (previousCodesignSetting === undefined) {
			delete Bun.env.BUN_NO_CODESIGN_MACHO_BINARY;
		} else {
			Bun.env.BUN_NO_CODESIGN_MACHO_BINARY = previousCodesignSetting;
		}
	}
}
