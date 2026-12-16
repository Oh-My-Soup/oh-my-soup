import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { defaultLocalModelInitializer } from "../src/core/embeddings";
import { resolveFastembedModel } from "../src/core/fastembed-model-cache";
import { writeEncoderFixture } from "./encoder-fixture";

describe("local encoder cache quarantine", () => {
	const model = "fast-bge-small-en-v1.5";
	let root: string;
	let cacheDir: string;
	let modelFile: string;
	let offline: string | undefined;

	beforeEach(async () => {
		offline = process.env.HF_HUB_OFFLINE;
		process.env.HF_HUB_OFFLINE = "1";
		root = await fs.mkdtemp(path.join(os.tmpdir(), "mnemopi-quarantine-"));
		cacheDir = path.join(root, "cache");
		const source = resolveFastembedModel(model, cacheDir)!;
		modelFile = await writeEncoderFixture(source.directory, path.basename(source.modelPath));
	});

	afterEach(async () => {
		if (offline === undefined) delete process.env.HF_HUB_OFFLINE;
		else process.env.HF_HUB_OFFLINE = offline;
		await fs.rm(root, { recursive: true, force: true });
	});

	test("offline repair isolates only the broken graph, never a path from its contents", async () => {
		const foreign = path.join(root, "foreign.onnx");
		const corrupt = `\0Load model from ${foreign} failed:Protobuf parsing failed.`;
		await fs.writeFile(foreign, "untouched");
		await fs.writeFile(modelFile, corrupt);
		const directory = path.dirname(modelFile);
		const before = await fs.readdir(directory);

		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow(/offline/i);

		expect(await Bun.file(modelFile).exists()).toBe(false);
		const after = await fs.readdir(directory);
		const quarantined = after.filter(name => name.startsWith(`${path.basename(modelFile)}.corrupt-`));
		expect(quarantined).toHaveLength(1);
		expect(await fs.readFile(path.join(directory, quarantined[0]), "utf8")).toBe(corrupt);
		const sidecars = before.filter(name => name !== path.basename(modelFile));
		expect(after.filter(name => name !== quarantined[0]).sort()).toEqual(sidecars.sort());
		expect(await fs.readFile(foreign, "utf8")).toBe("untouched");
	});

	test("an invalid config does not quarantine a decodable graph", async () => {
		const graph = await fs.readFile(modelFile);
		const directory = path.dirname(modelFile);
		const before = await fs.readdir(directory);
		await fs.writeFile(path.join(directory, "config.json"), "{");

		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow(SyntaxError);

		expect(await fs.readFile(modelFile)).toEqual(graph);
		expect(await fs.readdir(directory)).toEqual(before);
	});

	test("a linked model directory cannot redirect quarantine outside the cache", async () => {
		const directory = path.dirname(modelFile);
		const foreign = path.join(root, "cache-sibling");
		await fs.writeFile(modelFile, "broken graph");
		await fs.rename(directory, foreign);
		await fs.symlink(foreign, directory, process.platform === "win32" ? "junction" : "dir");
		const before = await fs.readdir(foreign);

		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow();

		expect(await fs.readFile(path.join(foreign, path.basename(modelFile)), "utf8")).toBe("broken graph");
		expect(await fs.readdir(foreign)).toEqual(before);
	});
});
