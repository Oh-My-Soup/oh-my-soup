// Buffer offsets are in 32-bit words; tensor indices count logical elements.
[[vk::binding(0, 0)]] StructuredBuffer<uint> W;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> S;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> IO;

struct Params
{
	uint a0, a1, a2, a3;
	uint a4, a5, a6, a7;
	uint a8, a9, a10, a11;
	uint a12, a13, a14, a15;
};
[[vk::push_constant]] ConstantBuffer<Params> p;

struct LinearTensor
{
	uint data;
	uint kind;
	uint flip;
	int zero;
	float scale;
};

LinearTensor linearTensor(uint base)
{
	LinearTensor w;
	w.data = base + 3;
	w.kind = W[base + 2];
	// Flipping bit 7 maps int8 to uint8 with a +128 bias. Shift the signed
	// zero point by the same amount so both encodings use one subtraction.
	w.flip = w.kind == 3 ? 128u : 0u;
	w.zero = asint(W[base + 1]) + int(w.flip);
	w.scale = asfloat(W[base]);
	return w;
}

float linearElement(LinearTensor w, uint index)
{
	if (w.kind == 1) return asfloat(W[w.data + index]);
	uint word = W[w.data + index / 4];
	uint q = (word >> (8 * (index % 4))) & 255u;
	return float(int(q ^ w.flip) - w.zero) * w.scale;
}

float weight(uint base, uint index)
{
	return linearElement(linearTensor(base), index);
}

// [scratchOffset, ioOffset, count]
[shader("compute")]
[numthreads(128, 1, 1)]
void loadState(uint3 tid : SV_DispatchThreadID)
{
	if (tid.x < p.a2) S[p.a0 + tid.x] = IO[p.a1 + tid.x];
}

[shader("compute")]
[numthreads(128, 1, 1)]
void saveState(uint3 tid : SV_DispatchThreadID)
{
	if (tid.x < p.a2) IO[p.a1 + tid.x] = S[p.a0 + tid.x];
}

// Read along the contiguous dimension of either matrix layout. In particular,
// the joiner's 8198/1025-column rows do not all begin on a word boundary.
float4 linearWeights4(LinearTensor w, uint index, uint remaining)
{
	if (remaining < 4)
	{
		float4 tail = 0.0f;
		[unroll]
		for (uint i = 0; i < 3; ++i)
			if (i < remaining) tail[i] = linearElement(w, index + i);
		return tail;
	}
	if (w.kind == 1)
	{
		uint start = w.data + index;
		return asfloat(uint4(W[start], W[start + 1], W[start + 2], W[start + 3]));
	}
	uint addr = w.data + index / 4;
	uint bits = W[addr];
	uint shift = 8 * (index % 4);
	if (shift != 0)
		bits = (bits >> shift) | (W[addr + 1] << (32 - shift));
	bits ^= w.flip * 0x01010101u;
	uint4 q = uint4(bits, bits >> 8, bits >> 16, bits >> 24) & 255u;
	return float4(int4(q) - w.zero) * w.scale;
}

float4 linearInput4(uint start, uint remaining)
{
	float4 v = 0.0f;
	[unroll]
	for (uint i = 0; i < 4; ++i)
		if (i < remaining) v[i] = S[start + i];
	return v;
}

groupshared float4 linearFirst[128];
groupshared float4 linearSecond[128];

// Both projections take [src, dst, weights, rows, inputs, outputs, transpose].
// For one or two tokens, split K across 32 lanes per four output columns.
// The second token reuses every matrix load and dequantization.
[shader("compute")]
[numthreads(128, 1, 1)]
void linearPair(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint inputs = p.a4;
	uint outputs = p.a5;
	bool pair = p.a3 == 2;
	bool transposed = p.a6 != 0;
	LinearTensor w = linearTensor(p.a2);
	uint team = transposed ? lane / 32 : lane % 4;
	uint part = transposed ? lane % 32 : lane / 4;
	uint col = gid.x * 16 + team * 4;
	float4 first = 0.0f;
	float4 second = 0.0f;
	if (transposed && col < outputs)
	{
		// Consecutive lanes consume consecutive packed words of one output.
		for (uint k = part * 4; k < inputs; k += 128)
		{
			float4 a = linearInput4(p.a0 + k, inputs - k);
			float4 b = 0.0f;
			if (pair) b = linearInput4(p.a0 + inputs + k, inputs - k);
			[unroll]
			for (uint i = 0; i < 4; ++i)
			{
				if (col + i >= outputs) continue;
				float4 v = linearWeights4(w, (col + i) * inputs + k, inputs - k);
				first[i] += dot(a, v);
				if (pair) second[i] += dot(b, v);
			}
		}
	}
	else if (col < outputs)
	{
		// Neighboring lanes span the output axis, broadcasting the input.
		for (uint k = part; k < inputs; k += 32)
		{
			float4 v = linearWeights4(w, k * outputs + col, outputs - col);
			first += S[p.a0 + k] * v;
			if (pair) second += S[p.a0 + inputs + k] * v;
		}
	}

	// Each lane publishes once, when its partial leaves the reduction.
	// Inactive teams participate in the same barriers as full teams.
	uint pitch = transposed ? 1 : 4;
	[unroll]
	for (uint stride = 16; stride > 0; stride >>= 1)
	{
		if (part >= stride && part < 2 * stride)
		{
			linearFirst[lane] = first;
			if (pair) linearSecond[lane] = second;
		}
		GroupMemoryBarrierWithGroupSync();
		if (part < stride)
		{
			first += linearFirst[lane + pitch * stride];
			if (pair) second += linearSecond[lane + pitch * stride];
		}
	}
	if (part != 0) return;
	[unroll]
	for (uint i = 0; i < 4; ++i)
	{
		if (col + i >= outputs) continue;
		S[p.a1 + col + i] = first[i];
		if (pair) S[p.a1 + outputs + col + i] = second[i];
	}
}

// A group produces 32 tokens x 32 outputs, advancing through K in tiles of 16.
// Each lane accumulates a 4 x 2 rectangle. Padding offsets shared-memory banks
// when the loaders scatter a packed word across adjacent rows or columns.
groupshared float4 linearX[8][16];
groupshared float linearW[16][33];

[shader("compute")]
[numthreads(128, 1, 1)]
void linearBlock(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint rows = p.a3;
	uint inputs = p.a4;
	uint outputs = p.a5;
	bool transposed = p.a6 != 0;
	LinearTensor w = linearTensor(p.a2);
	uint row = gid.y * 32 + lane / 16;
	uint col = gid.x * 32 + lane % 16;
	float4 left = 0.0f;
	float4 right = 0.0f;
	for (uint start = 0; start < inputs; start += 16)
	{
		uint kx = start + lane % 16;
		float4 x = 0.0f;
		[unroll]
		for (uint i = 0; i < 4; ++i)
			if (row + 8 * i < rows && kx < inputs)
				x[i] = S[p.a0 + (row + 8 * i) * inputs + kx];
		linearX[lane / 16][lane % 16] = x;

		// Load four contiguous values in either layout and transpose only
		// within shared memory. Zero-fill both tails before the barrier.
		uint tileK = transposed ? (lane % 4) * 4 : lane / 8;
		uint tileCol = transposed ? lane / 4 : (lane % 8) * 4;
		uint k = start + tileK;
		uint c = gid.x * 32 + tileCol;
		float4 v = 0.0f;
		if (k < inputs && c < outputs)
		{
			if (transposed) v = linearWeights4(w, c * inputs + k, inputs - k);
			else v = linearWeights4(w, k * outputs + c, outputs - c);
		}
		[unroll]
		for (uint i = 0; i < 4; ++i)
		{
			if (transposed) linearW[tileK + i][tileCol] = v[i];
			else linearW[tileK][tileCol + i] = v[i];
		}
		GroupMemoryBarrierWithGroupSync();
		[unroll]
		for (uint j = 0; j < 16; ++j)
		{
			float4 a = linearX[lane / 16][j];
			left += a * linearW[j][lane % 16];
			right += a * linearW[j][lane % 16 + 16];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	[unroll]
	for (uint i = 0; i < 4; ++i)
	{
		if (row + 8 * i >= rows) continue;
		uint dst = p.a1 + (row + 8 * i) * outputs + col;
		if (col < outputs) S[dst] = left[i];
		if (col + 16 < outputs) S[dst + 16] = right[i];
	}
}
