import { expect, it } from "bun:test";
import { openFalconMixer } from "@oh-my-soup/pi-coding-agent/tiny/falcon";

it("keeps independent Mamba2 state per channel across convolution wrap and clears both histories on reset", () => {
	const l = Math.LN2;
	const mixer = openFalconMixer({
		headDim: 2,
		stateDim: 2,
		groups: 1,
		// Repeated inputs flip the sign of each x and of the first coordinate of B and C on step two.
		convWeight: Float32Array.of(-2, 1, -2, 1, -2, 1, -2, 1, -2, 1, 0, 1, -2, 1, 0, 1),
		convBias: Float32Array.of(0, 0, 0, 0, 0, -2 * l, 0, 0),
		aLog: Float32Array.of(0, l),
		d: Float32Array.of(0.5, -1),
		dtBias: Float32Array.of(1, 0),
		multipliers: [2, 0.5, 4, 0.25, 2],
	});
	const projected = Float32Array.of(
		l / 2,
		-l / 2,
		-l / 2,
		l / 2, // z
		2 * l,
		-2 * l,
		2 * l,
		-2 * l, // x
		l / 4,
		l / 4, // B
		-4 * l,
		4 * l, // C
		-0.5,
		Math.log(3) / 2, // dt
	);
	const first = new Float32Array(4);
	const second = new Float32Array(4);
	const third = new Float32Array(4);
	mixer.step(projected.slice(), first);
	mixer.step(projected.slice(), second);
	mixer.step(projected.slice(), third);

	// SiLU(ln 2) = 2u and SiLU(-ln 2) = -u. In units of u the first B,C are (2,-1),(-1,2),
	// then (-1,-1),(2,2). Expand the three readouts directly from their pairwise dot products.
	const u = l / 3;
	const gate = [2 * u, -u, -u, 2 * u];
	for (let i = 0; i < 4; i++) {
		const x1 = i % 2 === 0 ? 2 * u : -u;
		const x2 = i % 2 === 0 ? -u : 2 * u;
		const dt = i < 2 ? l : 2 * l;
		const decay = i < 2 ? 0.5 : 1 / 16;
		const skip = i < 2 ? 0.5 : -1;
		const current = -4 * u * u * dt;
		const past = 2 * u * u * dt * decay * x1;
		expect(first[i]).toBeCloseTo(gate[i] * x1 * (skip + current), 6);
		expect(second[i]).toBeCloseTo(gate[i] * (x2 * (skip + current) + past), 6);
		expect(third[i]).toBeCloseTo(gate[i] * (x2 * (skip + current * (1 + decay)) + past * decay), 6);
	}

	mixer.reset();
	const replay = new Float32Array(4);
	mixer.step(projected, replay);
	expect(replay).toEqual(first);
});
