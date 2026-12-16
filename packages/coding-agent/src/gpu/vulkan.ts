import { compileSlang } from "@oh-my-soup/pi-mnemopi/core/slang-compiler";
import { slangLibraryPath } from "@oh-my-soup/pi-mnemopi/core/slang-path";
import {
	allocate,
	buildLayout,
	buildPipeline,
	commands,
	COMPUTE_SHADER,
	descriptorSets,
	DEVICE_LOCAL,
	HOST_COHERENT,
	map,
	STORAGE_BUFFER,
} from "@oh-my-soup/pi-mnemopi/core/slang-vulkan";
import { type Device, openDevice } from "@oh-my-soup/pi-mnemopi/core/vulkan-api";
import { LRUCache } from "@oh-my-soup/pi-utils/lru";
import source from "./compute.slang" with { type: "text" };
import { type GpuJob, type GpuOperation, MAX_VALUES } from "./protocol";

// compileSlang enumerates entry points in source order.
const KERNELS = ["elementwise", "reduceRows", "multiplyTiles"] as const;
const OP = {
	add: 0,
	sub: 1,
	mul: 2,
	div: 3,
	sum: 4,
	mean: 5,
	min: 6,
	max: 7,
	dot: 8,
	cosine: 9,
	distance: 10,
	matmul: 11,
	kernel: 12,
} satisfies Record<GpuOperation, number>;
const LANES = 128;
const MAX_GROUPS = 65_535;
const MAX_PARTS = 1024;
const RANGE_BYTES = MAX_VALUES * Float32Array.BYTES_PER_ELEMENT;
const PARTIAL_BYTES = MAX_PARTS * 32; // float3 terms + float2 scale, including std430 padding

interface CachedPipeline {
	pipeline: bigint;
	resources: DisposableStack;
}

/** One synchronous worker owns the device, mappings and command buffer. */
export class ComputeDevice {
	readonly name: string;
	readonly #library: string;
	readonly #gpu: Device;
	readonly #layout: bigint;
	readonly #sets: BigUint64Array;
	readonly #queue;
	readonly #io: Float32Array;
	readonly #push = new Uint32Array(8);
	readonly #pipelines: Record<(typeof KERNELS)[number], bigint> = Object.create(null);
	readonly #expressions = new LRUCache<string, CachedPipeline>({
		max: 16,
		dispose: entry => entry.resources.dispose(),
	});
	readonly #resources: DisposableStack;

	constructor() {
		const library = slangLibraryPath();
		if (!library) throw new Error("Slang compiler not found. Set SLANG_DIR to the SDK root or put slangc on PATH.");
		this.#library = library;
		using startup = new DisposableStack();
		const gpu = openDevice(startup, {
			float16: false,
			storageRanges: [RANGE_BYTES, RANGE_BYTES, RANGE_BYTES, PARTIAL_BYTES],
			storageBindings: 4,
			uniformBytes: 0,
			pushBytes: this.#push.byteLength,
			groupCount: [MAX_GROUPS, MAX_GROUPS, 1],
			groupSize: [LANES, 8, 1],
			invocations: LANES,
			sharedBytes: LANES * 32,
		});
		this.#gpu = gpu;
		this.name = gpu.name;
		const { setLayout, layout } = buildLayout(gpu, [0, 1, 2, 3], this.#push.byteLength);
		this.#layout = layout;
		const code = compileSlang(library, source, "spirv", KERNELS);
		for (const kernel of KERNELS) this.#pipelines[kernel] = buildPipeline(gpu, startup, layout, code[kernel]);

		const host = allocate(gpu, startup, 3 * RANGE_BYTES, STORAGE_BUFFER, HOST_COHERENT);
		this.#io = new Float32Array(map(gpu, startup, host));
		const partials = allocate(gpu, startup, PARTIAL_BYTES, STORAGE_BUFFER, DEVICE_LOCAL);
		const { sets, bind, update } = descriptorSets(gpu, new BigUint64Array([setLayout]), 4, 4, false);
		for (let i = 0; i < 3; i++) bind(0, i, i, host.buffer, i * RANGE_BYTES, RANGE_BYTES);
		bind(0, 3, 3, partials.buffer, 0, PARTIAL_BYTES);
		update(4);
		this.#sets = sets;
		this.#queue = commands(gpu);
		startup.defer(() => this.#expressions.clear());
		this.#resources = startup.move();
	}

	#expressionPipeline(expression: string): bigint {
		const cached = this.#expressions.get(expression);
		if (cached) return cached.pipeline;
		const shader = `#define GPU_EXPRESSION (${expression})\n${source}`;
		const { evaluate } = compileSlang(this.#library, shader, "spirv", ["evaluate"]);
		using scope = new DisposableStack();
		const pipeline = buildPipeline(this.#gpu, scope, this.#layout, evaluate);
		// submit() waits for its fence, so eviction can destroy an old pipeline immediately.
		this.#expressions.set(expression, { pipeline, resources: scope.move() });
		return pipeline;
	}

	/** The engine validates the job and passes only compileExpression's canonical Slang, never job.expression. */
	run(job: GpuJob, expression?: string): Float32Array {
		if (this.#resources.disposed) throw new Error("Compute GPU closed");
		const { a, b, op } = job;
		const matrix = op === "matmul";
		const query = op === "cosine" || op === "distance";
		const pointwise = OP[op] <= OP.div || op === "kernel";
		const width = matrix ? job.inner! : query ? b!.length : pointwise ? 1 : a.length;
		const cols = matrix ? job.cols! : 1;
		const rows = matrix ? job.rows! : a.length / width;
		const count = rows * cols;
		if (
			a.length > MAX_VALUES ||
			(b && b.length > MAX_VALUES) ||
			!Number.isInteger(count) ||
			count < 1 ||
			count > MAX_VALUES
		) {
			throw new RangeError("Compute job exceeds mapped buffer bounds");
		}

		let pipeline = this.#pipelines.elementwise;
		let x = Math.ceil(count / LANES);
		let y = 1;
		let parts = 1;
		if (op === "kernel") {
			if (!expression) throw new Error("Missing compiled GPU expression");
			pipeline = this.#expressionPipeline(expression);
		} else if (matrix && width > 16 && width <= 4096) {
			pipeline = this.#pipelines.multiplyTiles;
			x = Math.ceil(cols / 16);
			y = Math.ceil(rows / 8);
		} else if (width > 16) {
			// With MAX_VALUES inputs, width > 16 implies <= 61,680 rows. For
			// matrix products above 4096, each dimension is at most 255.
			pipeline = this.#pipelines.reduceRows;
			parts = Math.max(1, Math.min(Math.ceil(width / 1024), Math.floor(MAX_PARTS / count)));
			x = count;
			y = parts;
		}
		if (!(x >= 1 && x <= MAX_GROUPS && y >= 1 && y <= MAX_GROUPS)) throw new RangeError("Invalid compute grid");

		this.#io.set(a);
		if (b) this.#io.set(b, MAX_VALUES);
		const push = this.#push;
		push[0] = OP[op];
		push[1] = count;
		push[2] = width;
		push[3] = cols;
		push[4] = rows;
		push[5] = parts;
		push[6] = 0;
		push[7] = b ? 1 : 0;

		const { vk } = this.#gpu;
		const { command, begin, barrier, end, submit } = this.#queue;
		begin();
		vk.vkCmdBindDescriptorSets(command, 1, this.#layout, 0, 1, this.#sets, 0, null);
		vk.vkCmdBindPipeline(command, 1, pipeline);
		vk.vkCmdPushConstants(command, this.#layout, COMPUTE_SHADER, 0, push.byteLength, push);
		vk.vkCmdDispatch(command, x, y, 1);
		if (parts > 1) {
			barrier();
			push[6] = 1;
			vk.vkCmdPushConstants(command, this.#layout, COMPUTE_SHADER, 0, push.byteLength, push);
			vk.vkCmdDispatch(command, x, 1, 1);
		}
		end();
		submit();
		// Do not expose mapped memory that is overwritten on the next call or unmapped on close.
		return this.#io.slice(2 * MAX_VALUES, 2 * MAX_VALUES + count);
	}

	close(): void {
		this.#resources.dispose();
	}
}
