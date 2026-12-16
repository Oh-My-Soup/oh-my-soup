import { Template } from "@huggingface/jinja";
import { Tokenizer } from "@huggingface/tokenizers";
import { modelFile, type ModelProgress } from "../inference/checkpoint";
import type { TinyChatMessage } from "./title-protocol";

// Assistant-mask statements in the Liquid templates don't render any text.
const GENERATION_STATEMENT = /{%-?\s*(?:endgeneration|generation)\s*-?%}/g;

interface TokenizerConfig {
	bos_token: string | null;
	eos_token: string;
	chat_template?: string;
}

export interface ChatTokenizer {
	encode(messages: readonly TinyChatMessage[], prefill?: string): number[];
	decode(ids: number[], skipSpecialTokens: boolean): string;
}

/** Compile once per resident model. Some repos embed the template; others ship it separately. */
export async function openChatTokenizer(repo: string, progress: ModelProgress): Promise<ChatTokenizer> {
	const [data, config]: [Record<string, unknown>, TokenizerConfig] = await Promise.all([
		modelFile(repo, "tokenizer.json", progress).then(file => Bun.file(file).json()),
		modelFile(repo, "tokenizer_config.json", progress).then(file => Bun.file(file).json()),
	]);
	const source =
		config.chat_template ?? (await Bun.file(await modelFile(repo, "chat_template.jinja", progress)).text());
	const template = new Template(source.replace(GENERATION_STATEMENT, ""));
	const tokenizer = new Tokenizer(data, config);
	return {
		encode(messages: readonly TinyChatMessage[], prefill = ""): number[] {
			const text = template.render({
				messages,
				bos_token: config.bos_token,
				eos_token: config.eos_token,
				add_generation_prompt: true,
				enable_thinking: false,
			});
			// Templates already include the required special tokens, including BOS.
			return tokenizer.encode(text + prefill, { add_special_tokens: false }).ids;
		},
		decode(ids: number[], skipSpecialTokens: boolean): string {
			if (!ids.length) return "";
			return tokenizer.decode(ids, {
				skip_special_tokens: skipSpecialTokens,
				clean_up_tokenization_spaces: false,
			});
		},
	};
}
