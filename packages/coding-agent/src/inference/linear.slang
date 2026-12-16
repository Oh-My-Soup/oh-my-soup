[[vk::binding(0, 0)]] StructuredBuffer<uint> W;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> X;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> IO;

struct Params
{
	uint base, bias, stride, inputs;
	uint outputs, rows, bits, nf4;
};
[[vk::push_constant]] ConstantBuffer<Params> p;

// Stage once into device-local storage before overwriting IO with outputs.
[shader("compute")]
[numthreads(128, 1, 1)]
void stageInput(uint3 tid : SV_DispatchThreadID)
{
	if (tid.x < p.base) X[tid.x] = IO[tid.x];
}

// k is four-aligned, so all four codes fit the same quantization group and
// packed word. A partial final word has zero input in the unused positions.
float4 weights4(uint col, uint k)
{
	uint row = p.base + col * p.stride;
	uint remaining = p.inputs - k;
	if (p.bits == 32)
	{
		float4 v = 0.0f;
		[unroll]
		for (uint i = 0; i < 4; ++i)
			if (i < remaining) v[i] = asfloat(W[row + k + i]);
		return v;
	}
	if (p.bits == 16)
	{
		uint addr = row + k / 2;
		uint a = W[addr];
		uint b = 0;
		if (remaining > 2) b = W[addr + 1];
		return f16tof32(uint4(a, a >> 16, b, b >> 16));
	}
	uint group = row + (k / 32) * (2 + p.bits);
	uint bit = (k % 32) * p.bits;
	uint word = W[group + 2 + bit / 32] >> (bit % 32);
	uint4 code = (word >> (uint4(0, 1, 2, 3) * p.bits)) & ((1u << p.bits) - 1);
	float4 v = float4(code);
	if (p.nf4 != 0) v = asfloat(uint4(W[code.x], W[code.y], W[code.z], W[code.w]));
	return asfloat(W[group]) + asfloat(W[group + 1]) * v;
}

float biasFor(uint col)
{
	if (p.bias == 0) return 0.0f;
	return asfloat(W[p.bias + col]);
}

groupshared float4 partials[128];

// Four teams of 32 lanes split the inner dimension. A lane reuses each
// decoded weight vector for up to four rows (including single-token decode).
[shader("compute")]
[numthreads(128, 1, 1)]
void projectVector(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint col = gid.x * 4 + lane / 32;
	uint part = lane % 32;
	float4 sum = 0.0f;
	if (col < p.outputs)
	{
		for (uint k = part * 4; k < p.inputs; k += 128)
		{
			float4 w = weights4(col, k);
			[unroll]
			for (uint row = 0; row < 4; ++row)
			{
				if (row >= p.rows) continue;
				float4 x = 0.0f;
				[unroll]
				for (uint i = 0; i < 4; ++i)
					if (k + i < p.inputs) x[i] = X[row * p.inputs + k + i];
				sum[row] += dot(x, w);
			}
		}
	}
	// Publish each lane exactly once as it leaves the reduction, avoiding
	// overwrites while another lane is still reading the previous step.
	[unroll]
	for (uint step = 16; step > 0; step >>= 1)
	{
		if (part >= step && part < 2 * step) partials[lane] = sum;
		GroupMemoryBarrierWithGroupSync();
		if (part < step) sum += partials[lane + step];
	}
	if (part != 0 || col >= p.outputs) return;
	float bias = biasFor(col);
	[unroll]
	for (uint row = 0; row < 4; ++row)
		if (row < p.rows) IO[row * p.outputs + col] = sum[row] + bias;
}

// 32 rows by 32 output columns, advancing 16 features per iteration. The
// shared transpose lets neighboring lanes load adjacent words of one row.
groupshared float4 inputTile[8][16];
groupshared float weightTile[16][33];

[shader("compute")]
[numthreads(128, 1, 1)]
void projectBlock(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint row = gid.y * 32 + lane / 16;
	uint col = gid.x * 32 + lane % 16;
	float4 left = 0.0f;
	float4 right = 0.0f;
	for (uint start = 0; start < p.inputs; start += 16)
	{
		uint kx = start + lane % 16;
		float4 x = 0.0f;
		[unroll]
		for (uint i = 0; i < 4; ++i)
			if (row + 8 * i < p.rows && kx < p.inputs)
				x[i] = X[(row + 8 * i) * p.inputs + kx];
		inputTile[lane / 16][lane % 16] = x;

		uint kw = (lane % 4) * 4;
		uint c = gid.x * 32 + lane / 4;
		float4 w = 0.0f;
		if (start + kw < p.inputs && c < p.outputs) w = weights4(c, start + kw);
		[unroll]
		for (uint i = 0; i < 4; ++i) weightTile[kw + i][lane / 4] = w[i];
		GroupMemoryBarrierWithGroupSync();
		[unroll]
		for (uint j = 0; j < 16; ++j)
		{
			float4 a = inputTile[lane / 16][j];
			left += a * weightTile[j][lane % 16];
			right += a * weightTile[j][lane % 16 + 16];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (col < p.outputs) left += biasFor(col);
	if (col + 16 < p.outputs) right += biasFor(col + 16);
	[unroll]
	for (uint i = 0; i < 4; ++i)
	{
		if (row + 8 * i >= p.rows) continue;
		uint dst = (row + 8 * i) * p.outputs + col;
		if (col < p.outputs) IO[dst] = left[i];
		if (col + 16 < p.outputs) IO[dst + 16] = right[i];
	}
}
