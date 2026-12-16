// Q/K/V are packed into host IO in [time, heads, 64] order. Keep K and V
// device-local across all 1500 queries; never materialize the attention matrix.
[[vk::binding(1, 0)]] RWStructuredBuffer<float> cache;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> io;

struct Params
{
	uint rows, width;
};
[[vk::push_constant]] ConstantBuffer<Params> p;

[shader("compute")]
[numthreads(128, 1, 1)]
void whisperKV(uint3 tid : SV_DispatchThreadID)
{
	uint n = p.rows * p.width;
	uint i = tid.x;
	if (i >= n) return;
	// Adjacent scoring lanes read consecutive times of a single key component.
	cache[(i % p.width) * p.rows + i / p.width] = io[n + i];
	cache[n + i] = io[2 * n + i];
}

groupshared float query[64];
groupshared float scores[1500];
groupshared float partial[128];

float reduceGroup(uint lane, float x, bool maximum)
{
	partial[lane] = x;
	GroupMemoryBarrierWithGroupSync();
	[unroll]
	for (uint stride = 64; stride > 0; stride >>= 1)
	{
		if (lane < stride)
		{
			float other = partial[lane + stride];
			x = maximum ? max(x, other) : x + other;
			partial[lane] = x;
		}
		GroupMemoryBarrierWithGroupSync();
	}
	float result = partial[0];
	GroupMemoryBarrierWithGroupSync();
	return result;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void whisperAttention(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
	uint head = group.y * 64;
	uint offset = group.x * p.width + head;
	if (lane < 64) query[lane] = io[offset + lane];
	GroupMemoryBarrierWithGroupSync();

	float high = -3.402823466e+38f;
	for (uint t = lane; t < p.rows; t += 128)
	{
		float score = 0.0f;
		[unroll]
		for (uint d = 0; d < 64; ++d)
			score += query[d] * cache[(head + d) * p.rows + t];
		score *= 0.125f;
		scores[t] = score;
		high = max(high, score);
	}
	high = reduceGroup(lane, high, true);
	float sum = 0.0f;
	for (uint t = lane; t < p.rows; t += 128)
	{
		float e = exp(scores[t] - high);
		scores[t] = e;
		sum += e;
	}
	sum = reduceGroup(lane, sum, false);

	// Two lanes per component sum the even and odd rows independently.
	float value = 0.0f;
	for (uint t = lane / 64; t < p.rows; t += 2)
		value += scores[t] * cache[(p.rows + t) * p.width + head + lane % 64];
	if (lane >= 64) partial[lane] = value;
	GroupMemoryBarrierWithGroupSync();
	if (lane < 64) io[offset + lane] = (value + partial[lane + 64]) / sum;
}
