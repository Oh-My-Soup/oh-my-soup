import * as path from "node:path";
import { BinaryWriter, WireType } from "@bufbuild/protobuf/wire";

/** Small cache entry with two attention heads, separate Q/K/V matrices and a non-square MLP. */
export async function writeEncoderFixture(
	directory: string,
	fileName = "model.onnx",
	activation: "FastGelu" | "Gelu" = "Gelu",
	modelType: "bert" | "xlm-roberta" = "bert",
): Promise<string> {
	const vocab = { "[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3, red: 4, blue: 5 };
	const tokenizer = {
		normalizer: { type: "Lowercase" },
		pre_tokenizer: { type: "WhitespaceSplit" },
		post_processor: { type: "BertProcessing", cls: ["[CLS]", 2], sep: ["[SEP]", 3] },
		decoder: { type: "WordPiece", prefix: "##", cleanup: true },
		model: {
			type: "WordPiece",
			unk_token: "[UNK]",
			continuing_subword_prefix: "##",
			max_input_chars_per_word: 100,
			vocab,
		},
	};
	const special = { cls_token: "[CLS]", sep_token: "[SEP]", unk_token: "[UNK]", pad_token: "[PAD]" };
	const config = {
		model_type: modelType,
		pad_token_id: 1,
		vocab_size: 6,
		type_vocab_size: 1,
		max_position_embeddings: 8,
		hidden_size: 4,
		num_attention_heads: 2,
		num_hidden_layers: 1,
		intermediate_size: 6,
		layer_norm_eps: 0.01,
	};

	// Encode the ONNX fields consumed by the checkpoint loader. Every parameter
	// is exactly representable in half precision, and no matrix is symmetric.
	const bytes = WireType.LengthDelimited;
	const graph = new BinaryWriter().tag(7, bytes).fork();
	function tensor(name: string, shape: number[], values: number[]) {
		graph.tag(5, bytes).fork();
		for (const dim of shape) graph.tag(1, WireType.Varint).uint32(dim);
		graph.tag(2, WireType.Varint).uint32(1);
		graph.tag(8, bytes).string(name);
		graph.tag(9, bytes).bytes(new Uint8Array(new Float32Array(values).buffer));
		graph.join();
	}
	function node(op: string, inputs: string[], output: string) {
		graph.tag(1, bytes).fork();
		for (const input of inputs) graph.tag(1, bytes).string(input);
		graph.tag(2, bytes).string(output);
		graph.tag(4, bytes).string(op);
		graph.join();
	}
	function values(length: number, seed: number): number[] {
		return Array.from({ length }, (_, i) => (((5 * i * i + (13 + seed) * i + 7 * seed) % 31) - 15) / 16);
	}
	function norm(name: string) {
		tensor(`${name}.LayerNorm.weight`, [4], [1, 0.75, 1.25, 0.5]);
		tensor(`${name}.LayerNorm.bias`, [4], [0, 0.125, -0.125, 0.25]);
	}
	function dense(name: string, src: string, rows: number, cols: number, seed: number) {
		const base = `encoder.layer.0.${name}`;
		tensor(`${base}.weight`, [rows, cols], values(rows * cols, seed));
		tensor(`${base}.bias`, [cols], values(cols, seed + 10));
		node("MatMul", [src, `${base}.weight`], `${name}.product`);
		node("Add", [`${name}.product`, `${base}.bias`], name);
	}
	tensor("embeddings.word_embeddings.weight", [6, 4], values(24, 1));
	tensor("embeddings.position_embeddings.weight", [8, 4], values(32, 2));
	tensor("embeddings.token_type_embeddings.weight", [1, 4], values(4, 3));
	norm("embeddings");
	dense("attention.self.query", "hidden", 4, 4, 4);
	dense("attention.self.key", "hidden", 4, 4, 5);
	dense("attention.self.value", "hidden", 4, 4, 6);
	node("Softmax", ["scores"], "probabilities");
	dense("attention.output.dense", "context", 4, 4, 7);
	norm("encoder.layer.0.attention.output");
	dense("intermediate.dense", "attentionOutput", 4, 6, 8);
	node(activation, ["intermediate.dense"], "activated");
	dense("output.dense", "activated", 6, 4, 9);
	norm("encoder.layer.0.output");

	const modelPath = path.join(directory, fileName);
	await Promise.all([
		Bun.write(modelPath, graph.join().finish()),
		Bun.write(path.join(directory, "config.json"), JSON.stringify(config)),
		Bun.write(path.join(directory, "tokenizer.json"), JSON.stringify(tokenizer)),
		Bun.write(path.join(directory, "tokenizer_config.json"), JSON.stringify({ model_max_length: 6 })),
		Bun.write(path.join(directory, "special_tokens_map.json"), JSON.stringify(special)),
	]);
	return modelPath;
}
