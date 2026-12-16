import * as path from "node:path";
import { type AddedToken, Tokenizer } from "@huggingface/tokenizers";

interface TokenizerFile {
	added_tokens?: AddedToken[];
	/** WordPiece indexes by token; Unigram stores [token, score] in ID order. */
	model: { vocab: Record<string, number> | [string, number][] };
}

interface BatchTokenizer {
	encodeBatch(texts: string[]): Promise<{ getIds(): number[] }[]>;
}

interface SpecialToken {
	content: string;
	single_word?: boolean;
	lstrip?: boolean;
	rstrip?: boolean;
	normalized?: boolean;
}

/** Each CPU or GPU submission consumes one unpadded sequence. */
export async function loadSlangTokenizer(modelPath: string, maxRows: number): Promise<BatchTokenizer> {
	const dir = path.dirname(modelPath);
	const [file, config, tokens] = await Promise.all([
		Bun.file(path.join(dir, "tokenizer.json")).json() as Promise<TokenizerFile>,
		Bun.file(path.join(dir, "tokenizer_config.json")).json() as Promise<{ model_max_length: number }>,
		Bun.file(path.join(dir, "special_tokens_map.json")).json() as Promise<Record<string, string | SpecialToken>>,
	]);
	const limit = Math.min(512, maxRows, config.model_max_length);
	// BERT-family encoders surround the input with two special tokens.
	if (!Number.isInteger(limit) || limit <= 2) throw new Error(`Invalid tokenizer length limit: ${limit}`);

	// The JS tokenizer builds its special-token matcher at construction. Apply the
	// sidecar first, keeping checkpoint IDs (including aliases such as BOS and CLS).
	const added = (file.added_tokens ??= []);
	for (const token of Object.values(tokens)) {
		const spec: SpecialToken = typeof token === "string" ? { content: token } : token;
		if (typeof spec?.content !== "string") continue;
		const existing = added.find(entry => entry.content === spec.content);
		if (existing) {
			existing.special = true;
			existing.normalized = spec.normalized ?? false;
			existing.single_word = spec.single_word ?? false;
			existing.lstrip = spec.lstrip ?? false;
			existing.rstrip = spec.rstrip ?? false;
			continue;
		}
		const { vocab } = file.model;
		const id = Array.isArray(vocab) ? vocab.findIndex(([text]) => text === spec.content) : vocab[spec.content];
		if (!Number.isInteger(id) || id < 0) throw new Error(`Missing special token: ${spec.content}`);
		added.push({
			id,
			content: spec.content,
			single_word: spec.single_word ?? false,
			lstrip: spec.lstrip ?? false,
			rstrip: spec.rstrip ?? false,
			normalized: spec.normalized ?? false,
			special: true,
		});
	}
	const tokenizer = new Tokenizer(file, config);
	function encode(text: string) {
		const { ids } = tokenizer.encode(text);
		if (ids.length > limit) {
			// Right-truncate the body, not the final SEP/EOS from the model's template.
			ids[limit - 1] = ids[ids.length - 1];
			ids.length = limit;
		}
		return { getIds: () => ids };
	}
	return {
		async encodeBatch(texts) {
			return texts.map(encode);
		},
	};
}
