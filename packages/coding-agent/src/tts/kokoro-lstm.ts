import type { Checkpoint } from "../inference/checkpoint";
import type { Linear, LinearEngine } from "../inference/linear";

const HIDDEN = 256;
const GATES = 4 * HIDDEN;

export function sigmoid(x: number): number {
	return 1 / (1 + Math.exp(-x));
}

/** PyTorch single-layer BiLSTM. Optional cumulative frame offsets repeat tokens before recurrence. */
export function openBiLstm(
	weights: Checkpoint,
	engine: LinearEngine,
	prefix: string,
	inputs: number,
): (x: Float32Array, offsets?: Uint32Array) => Float32Array {
	const directions: { input: Linear; recurrent: Linear }[] = [];
	for (const suffix of ["", "_reverse"]) {
		const bias = weights.get(`${prefix}.bias_ih_l0${suffix}`, [GATES]);
		const recurrentBias = weights.get(`${prefix}.bias_hh_l0${suffix}`, [GATES]);
		for (let i = 0; i < GATES; i++) bias[i] += recurrentBias[i];
		directions.push({
			input: engine.linear(weights.get(`${prefix}.weight_ih_l0${suffix}`, [GATES, inputs]), inputs, GATES, bias),
			recurrent: engine.linear(weights.get(`${prefix}.weight_hh_l0${suffix}`, [GATES, HIDDEN]), HIDDEN, GATES),
		});
	}
	const hidden = new Float32Array(HIDDEN);
	const cell = new Float32Array(HIDDEN);
	const recurrent = new Float32Array(GATES);

	return (x, offsets) => {
		const tokens = x.length / inputs;
		const frames = offsets ? offsets[tokens] : tokens;
		const output = new Float32Array(frames * 2 * HIDDEN);
		// Project all unique inputs in one dispatch. Only the recurrent gates depend on frame order.
		const gates = new Float32Array(tokens * GATES);
		for (let d = 0; d < directions.length; d++) {
			const direction = directions[d];
			direction.input(x, gates);
			cell.fill(0);
			recurrent.fill(0); // W_hh @ h_0 is zero in both directions.
			let step = 0;
			for (let row = 0; row < tokens; row++) {
				const token = d === 0 ? row : tokens - 1 - row;
				const base = token * GATES;
				const count = offsets ? offsets[token + 1] - offsets[token] : 1;
				for (let repeat = 0; repeat < count; repeat++, step++) {
					if (step !== 0) direction.recurrent(hidden, recurrent);
					// Gate rows are contiguous in IFGO order in both checkpoint directions.
					for (let i = 0; i < HIDDEN; i++) {
						const f = HIDDEN + i;
						const g = 2 * HIDDEN + i;
						const o = 3 * HIDDEN + i;
						const input = sigmoid(gates[base + i] + recurrent[i]);
						const forget = sigmoid(gates[base + f] + recurrent[f]);
						const candidate = Math.tanh(gates[base + g] + recurrent[g]);
						cell[i] = forget * cell[i] + input * candidate;
						hidden[i] = sigmoid(gates[base + o] + recurrent[o]) * Math.tanh(cell[i]);
					}
					const frame = d === 0 ? step : frames - 1 - step;
					output.set(hidden, (2 * frame + d) * HIDDEN);
				}
			}
		}
		return output;
	};
}
