[[vk::binding(0, 0)]] StructuredBuffer<float> A;
[[vk::binding(1, 0)]] StructuredBuffer<float> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> outputValues;

struct Params
{
	uint op, count, width, cols;
	uint rows, parts, finalPass, hasB;
};
[[vk::push_constant]] ConstantBuffer<Params> p;

#ifdef GPU_EXPRESSION
[shader("compute")]
[numthreads(128, 1, 1)]
void evaluate(uint3 tid : SV_DispatchThreadID)
{
	if (tid.x >= p.count) return;
	float x = A[tid.x];
	float y = p.hasB != 0 ? B[tid.x] : 0.0f;
	float i = float(tid.x);
	float n = float(p.count);
	outputValues[tid.x] = GPU_EXPRESSION;
}
#else
// Operation codes and entry point order match vulkan.ts.
static const uint ADD = 0, SUB = 1, MUL = 2, DIV = 3;
static const uint SUM = 4, MEAN = 5, MINIMUM = 6, MAXIMUM = 7;
static const uint DOT = 8, COSINE = 9, DISTANCE = 10, MATMUL = 11;

struct Partial
{
	float3 terms; // scalar result, or (xy, xx, yy) in scaled coordinates
	float2 scale;
};
[[vk::binding(3, 0)]] RWStructuredBuffer<Partial> partials;

Partial identity()
{
	Partial result;
	result.terms = 0.0f;
	result.scale = 1e-30f;
	if (p.op == MINIMUM) result.terms.x = 3.402823466e38f;
	if (p.op == MAXIMUM) result.terms.x = -3.402823466e38f;
	return result;
}

// Keep ordinary inputs unscaled. For extreme magnitudes track the largest
// scale per vector, bounded so both the scale and its reciprocal are normal.
float normScale(float x)
{
	float m = abs(x);
	return m >= 1e-6f && m <= 1e6f ? 1.0f : clamp(m, 1e-30f, 1e30f);
}

void rescale(inout Partial value, float2 scale)
{
	if (any(value.scale != scale))
	{
		float2 r = value.scale / scale;
		value.terms *= float3(r.x * r.y, r.x * r.x, r.y * r.y);
		value.scale = scale;
	}
}

Partial combine(Partial a, Partial b)
{
	if (p.op == MINIMUM) a.terms.x = min(a.terms.x, b.terms.x);
	else if (p.op == MAXIMUM) a.terms.x = max(a.terms.x, b.terms.x);
	else
	{
		if (p.op == COSINE || p.op == DISTANCE)
		{
			float2 scale = max(a.scale, b.scale);
			rescale(a, scale);
			rescale(b, scale);
		}
		a.terms += b.terms;
	}
	return a;
}

// A scalar reduction is one row; a row query has one output column.
// Long, narrow matrix products also split the inner dimension across lanes.
Partial accumulate(uint index, uint first, uint stride)
{
	uint row = index / p.cols;
	uint col = index % p.cols;
	Partial value = identity();
	for (uint k = first; k < p.width; k += stride)
	{
		float a = A[row * p.width + k];
		if (p.op == SUM || p.op == MEAN) value.terms.x += a;
		else if (p.op == MINIMUM) value.terms.x = min(value.terms.x, a);
		else if (p.op == MAXIMUM) value.terms.x = max(value.terms.x, a);
		else
		{
			float b = B[k * p.cols + col];
			if (p.op == DOT || p.op == MATMUL) value.terms.x += a * b;
			else if (p.op == DISTANCE)
			{
				float d = a - b;
				rescale(value, float2(max(value.scale.x, normScale(d)), value.scale.y));
				d /= value.scale.x;
				value.terms.y += d * d;
			}
			else
			{
				rescale(value, max(value.scale, float2(normScale(a), normScale(b))));
				float2 v = float2(a, b) / value.scale;
				value.terms += float3(v.x * v.y, v.x * v.x, v.y * v.y);
			}
		}
	}
	return value;
}

float finish(Partial result)
{
	float3 value = result.terms;
	if (p.op == MEAN) return value.x / float(p.width);
	if (p.op == DISTANCE) return sqrt(value.y) * result.scale.x;
	if (p.op == COSINE)
	{
		if (value.y == 0.0f || value.z == 0.0f) return 0.0f;
		return value.x / sqrt(value.y) / sqrt(value.z);
	}
	return value.x;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void elementwise(uint3 tid : SV_DispatchThreadID)
{
	uint index = tid.x;
	if (index >= p.count) return;
	if (p.op == ADD) outputValues[index] = A[index] + B[index];
	else if (p.op == SUB) outputValues[index] = A[index] - B[index];
	else if (p.op == MUL) outputValues[index] = A[index] * B[index];
	else if (p.op == DIV) outputValues[index] = A[index] / B[index];
	else outputValues[index] = finish(accumulate(index, 0, 1));
}

groupshared Partial sums[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void reduceRows(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint base = gid.x * p.parts;
	Partial value;
	if (p.finalPass != 0)
	{
		value = identity();
		for (uint part = lane; part < p.parts; part += 128)
			value = combine(value, partials[base + part]);
	}
	else value = accumulate(gid.x, gid.y * 128 + lane, p.parts * 128);

	// Each lane publishes once, when it leaves the reduction. No slot is
	// overwritten while the preceding step may still be reading it.
	[unroll]
	for (uint step = 64; step > 0; step >>= 1)
	{
		if (lane >= step && lane < 2 * step) sums[lane] = value;
		GroupMemoryBarrierWithGroupSync();
		if (lane < step) value = combine(value, sums[lane + step]);
	}
	if (lane != 0) return;
	if (p.parts == 1 || p.finalPass != 0) outputValues[gid.x] = finish(value);
	else partials[base + gid.y] = value;
}

groupshared float leftTile[8][16];
groupshared float rightTile[16][16];

[shader("compute")]
[numthreads(16, 8, 1)]
void multiplyTiles(uint3 tid : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID)
{
	bool valid = tid.y < p.rows && tid.x < p.cols;
	float result = 0.0f;
	for (uint start = 0; start < p.width; start += 16)
	{
		// Lanes outside the result rectangle still supply inputs to their peers.
		float a = 0.0f;
		if (tid.y < p.rows && start + lid.x < p.width)
			a = A[tid.y * p.width + start + lid.x];
		leftTile[lid.y][lid.x] = a;
		[unroll]
		for (uint offset = 0; offset < 16; offset += 8)
		{
			uint j = lid.y + offset;
			float b = 0.0f;
			if (tid.x < p.cols && start + j < p.width)
				b = B[(start + j) * p.cols + tid.x];
			rightTile[j][lid.x] = b;
		}
		GroupMemoryBarrierWithGroupSync();
		if (valid)
		{
			[unroll]
			for (uint k = 0; k < 16; ++k)
				result += leftTile[lid.y][k] * rightTile[k][lid.x];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (valid) outputValues[tid.y * p.cols + tid.x] = result;
}
#endif
