import { BinaryReader, WireType } from "@bufbuild/protobuf/wire";

/** Only the ONNX fields needed to recover model parameters, not an executable graph. */
export interface OnnxNode {
	op: string;
	inputs: string[];
	output: string;
	heads?: number;
}

export interface OnnxTensor {
	name: string;
	dims: number[];
	dataType: number;
	raw?: Uint8Array;
	/** Single FLOAT, UINT8 or INT8 value encoded in float_data or int32_data. */
	scalar?: number;
	external?: { offset: number; length?: number };
}

export interface OnnxGraph {
	nodes: OnnxNode[];
	initializers: Map<string, OnnxTensor>;
}

const utf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

function identifier(reader: BinaryReader): string {
	const bytes = reader.bytes();
	if (bytes.length > 1024) throw new Error("Oversized ONNX identifier");
	return utf8.decode(bytes);
}

function readAttribute(reader: BinaryReader, node: OnnxNode): void {
	let name = "";
	let value: number | undefined;
	while (reader.pos < reader.len) {
		const [field, wire] = reader.tag();
		if (field === 1 && wire === WireType.LengthDelimited) name = identifier(reader);
		else if (field === 3 && wire === WireType.Varint) value = Number(reader.int64());
		else reader.skip(wire, field);
	}
	if (name === "num_heads") node.heads = value;
}

function readNode(reader: BinaryReader): OnnxNode {
	const node: OnnxNode = { op: "", inputs: [], output: "" };
	while (reader.pos < reader.len) {
		const [field, wire] = reader.tag();
		if (wire !== WireType.LengthDelimited) reader.skip(wire, field);
		else if (field === 1) {
			if (node.inputs.length >= 32) throw new Error("Too many ONNX node inputs");
			node.inputs.push(identifier(reader));
		} else if (field === 2 && !node.output) node.output = identifier(reader);
		else if (field === 4) node.op = identifier(reader);
		else if (field === 5) readAttribute(new BinaryReader(reader.bytes()), node);
		else reader.skip(wire, field);
	}
	return node;
}

function readExternalEntry(reader: BinaryReader, entries: Map<string, string>): void {
	let key = "";
	let value = "";
	while (reader.pos < reader.len) {
		const [field, wire] = reader.tag();
		if (field === 1 && wire === WireType.LengthDelimited) key = identifier(reader);
		else if (field === 2 && wire === WireType.LengthDelimited) value = identifier(reader);
		else reader.skip(wire, field);
	}
	if (key === "location" || key === "offset" || key === "length") {
		if (entries.has(key)) throw new Error(`Duplicate ONNX external ${key}`);
		entries.set(key, value);
	}
}

function externalNumber(value: string): number {
	if (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value))) throw new Error("Invalid ONNX external range");
	return Number(value);
}

function readDimension(reader: BinaryReader, dims: number[]): void {
	if (dims.length >= 8) throw new Error("Unsupported ONNX tensor rank");
	dims.push(Number(reader.int64()));
}

function readTensor(reader: BinaryReader): OnnxTensor {
	const tensor: OnnxTensor = { name: "", dims: [], dataType: 0 };
	let entries: Map<string, string> | undefined;
	let location = 0;
	let typedField: number | undefined;
	let scalar: number | undefined;
	while (reader.pos < reader.len) {
		const [field, wire] = reader.tag();
		if (field === 1 && wire === WireType.Varint) readDimension(reader, tensor.dims);
		else if (field === 1 && wire === WireType.LengthDelimited) {
			const packed = new BinaryReader(reader.bytes());
			while (packed.pos < packed.len) readDimension(packed, tensor.dims);
		} else if (field === 2 && wire === WireType.Varint) tensor.dataType = reader.int32();
		else if (field === 4 || field === 5) {
			// Quantization parameters use repeated fields, packed or unpacked.
			// Keep only a single value; never expand whole arrays into JS numbers.
			const packed = wire === WireType.LengthDelimited;
			if (!packed && wire !== (field === 4 ? WireType.Bit32 : WireType.Varint)) {
				throw new Error("Invalid ONNX typed tensor wire type");
			}
			const data = packed ? new BinaryReader(reader.bytes()) : reader;
			const value = field === 4 ? data.float() : data.int32();
			scalar = typedField === undefined && (!packed || data.pos === data.len) ? value : undefined;
			typedField = field;
		} else if (field === 8 && wire === WireType.LengthDelimited) tensor.name = identifier(reader);
		else if (field === 9 && wire === WireType.LengthDelimited) tensor.raw = reader.bytes();
		else if (field === 13 && wire === WireType.LengthDelimited) {
			entries ??= new Map();
			readExternalEntry(new BinaryReader(reader.bytes()), entries);
		} else if (field === 14 && wire === WireType.Varint) location = reader.int32();
		else reader.skip(wire, field);
	}
	if (typedField !== undefined) {
		if (tensor.raw || location !== 0 || entries) throw new Error(`${tensor.name}: conflicting ONNX tensor data`);
		const type = tensor.dataType;
		if ((typedField === 4 && type === 1) || (typedField === 5 && (type === 2 || type === 3))) {
			tensor.scalar = scalar;
		}
	}
	if (location !== 0 || entries) {
		// FastEmbed has just one external sidecar. Never resolve a path supplied by the graph.
		if (location !== 1 || tensor.raw || entries?.get("location") !== "model.onnx_data") {
			throw new Error(`${tensor.name}: invalid ONNX external data location`);
		}
		const length = entries.get("length");
		tensor.external = {
			offset: externalNumber(entries.get("offset") ?? "0"),
			length: length === undefined ? undefined : externalNumber(length),
		};
	}
	return tensor;
}

function readGraph(reader: BinaryReader): OnnxGraph {
	const graph: OnnxGraph = { nodes: [], initializers: new Map() };
	while (reader.pos < reader.len) {
		const [field, wire] = reader.tag();
		if (field === 1 && wire === WireType.LengthDelimited) {
			if (graph.nodes.length >= 16384) throw new Error("Too many ONNX encoder nodes");
			graph.nodes.push(readNode(new BinaryReader(reader.bytes())));
		} else if (field === 5 && wire === WireType.LengthDelimited) {
			if (graph.initializers.size >= 4096) throw new Error("Too many ONNX encoder tensors");
			const tensor = readTensor(new BinaryReader(reader.bytes()));
			if (!tensor.name || graph.initializers.has(tensor.name))
				throw new Error(`Invalid ONNX tensor name: ${tensor.name}`);
			graph.initializers.set(tensor.name, tensor);
		} else reader.skip(wire, field);
	}
	return graph;
}

/** Distinguish malformed protobufs from unsupported model layouts and I/O failures. */
export class OnnxDecodeError extends Error {
	override name = "OnnxDecodeError";
}

/** BinaryReader.bytes() borrows subarrays, including potentially unaligned TensorProto.raw_data. */
export function decodeOnnx(bytes: Uint8Array): OnnxGraph {
	try {
		const reader = new BinaryReader(bytes);
		while (reader.pos < reader.len) {
			const [field, wire] = reader.tag();
			if (field === 7 && wire === WireType.LengthDelimited) return readGraph(new BinaryReader(reader.bytes()));
			reader.skip(wire, field);
		}
		throw new Error("Missing ONNX graph");
	} catch (cause) {
		throw new OnnxDecodeError(cause instanceof Error ? cause.message : String(cause), { cause });
	}
}
