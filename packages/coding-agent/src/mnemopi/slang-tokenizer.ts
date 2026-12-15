import { createRequire } from "node:module";
import * as path from "node:path";
import { fastembedRuntimeInstallPlan } from "@oh-my-soup/pi-mnemopi/core/fastembed-runtime";
import {
	ensureRuntimeInstalled,
	getFastembedRuntimeDir,
	installRuntimeModuleResolver,
	resolveRuntimeModule,
} from "@oh-my-soup/pi-utils";

const TOKENIZERS = "@anush008/tokenizers";

// The native addon is optional, including in source checkouts. Only describe the API we use.
interface Tokenizer {
	setTruncation(maxLength: number): void;
	disablePadding(): void;
	addSpecialTokens(tokens: string[]): void;
	addAddedTokens(tokens: AddedToken[]): number;
	encodeBatch(texts: string[]): Promise<{ getIds(): number[] }[]>;
}

interface AddedToken {
	getContent(): string;
}

interface TokenizersModule {
	Tokenizer: { fromFile(file: string): Tokenizer };
	AddedToken: new (
		content: string,
		isSpecial: boolean,
		options: { singleWord?: boolean; leftStrip?: boolean; rightStrip?: boolean; normalized?: boolean },
	) => AddedToken;
}

function cachedTokenizers(runtimeDir: string): TokenizersModule | null {
	const runtimeNodeModules = path.join(runtimeDir, "node_modules");
	const entry = resolveRuntimeModule(runtimeNodeModules, TOKENIZERS);
	if (!entry) return null;
	// The wrapper requires its platform-specific .node binding synchronously. Limit
	// the compiled-Bun resolver override to that require, not the worker's lifetime.
	const uninstall = installRuntimeModuleResolver({ runtimeNodeModules });
	try {
		return createRequire(entry)(entry);
	} finally {
		uninstall();
	}
}

async function loadTokenizers(): Promise<TokenizersModule> {
	const root = getFastembedRuntimeDir();
	const plan = fastembedRuntimeInstallPlan();
	try {
		const cached = cachedTokenizers(path.join(root, plan.versionKey));
		if (cached) return cached;
	} catch (error) {
		// A cache from another platform may contain the wrapper but not our native addon.
		const code = (error as NodeJS.ErrnoException).code;
		if (code !== "MODULE_NOT_FOUND" && code !== "ERR_MODULE_NOT_FOUND") throw error;
	}

	// A Slang-only installation needs neither FastEmbed nor its ONNX runtime.
	const version = plan.install.overrides?.[TOKENIZERS];
	if (!version) throw new Error(`Missing runtime version for ${TOKENIZERS}`);
	const runtimeDir = await ensureRuntimeInstalled({
		runtimeDir: path.join(root, `tokenizers-${version}`),
		install: { dependencies: { [TOKENIZERS]: version } },
	});
	const installed = cachedTokenizers(runtimeDir);
	if (!installed) throw new Error(`Unable to resolve ${TOKENIZERS} in ${runtimeDir}`);
	return installed;
}

interface SpecialToken {
	content: string;
	single_word?: boolean;
	lstrip?: boolean;
	rstrip?: boolean;
	normalized?: boolean;
}

/** Match FastEmbed's tokenizer settings, except each GPU submission is one unpadded sequence. */
export async function loadSlangTokenizer(modelPath: string, maxRows: number): Promise<Tokenizer> {
	const dir = path.dirname(modelPath);
	const [{ Tokenizer, AddedToken }, config, tokens] = await Promise.all([
		loadTokenizers(),
		Bun.file(path.join(dir, "tokenizer_config.json")).json() as Promise<{ model_max_length: number }>,
		Bun.file(path.join(dir, "special_tokens_map.json")).json() as Promise<Record<string, string | SpecialToken>>,
	]);
	const limit = Math.min(512, maxRows, config.model_max_length);
	// BERT-family encoders surround the input with two special tokens.
	if (!Number.isInteger(limit) || limit <= 2) throw new Error(`Invalid tokenizer length limit: ${limit}`);
	const tokenizer = Tokenizer.fromFile(path.join(dir, "tokenizer.json"));
	tokenizer.setTruncation(limit);
	tokenizer.disablePadding();
	for (const token of Object.values(tokens)) {
		if (typeof token === "string") {
			tokenizer.addSpecialTokens([token]);
		} else if (typeof token?.content === "string") {
			tokenizer.addAddedTokens([
				new AddedToken(token.content, true, {
					singleWord: token.single_word,
					leftStrip: token.lstrip,
					rightStrip: token.rstrip,
					normalized: token.normalized,
				}),
			]);
		}
	}
	return tokenizer;
}
