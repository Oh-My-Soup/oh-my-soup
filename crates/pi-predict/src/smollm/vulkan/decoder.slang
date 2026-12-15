// All offsets are in 32-bit words. Dispatch Y selects a token within the chunk.
[[vk::binding(0, 0)]] StructuredBuffer<uint> W;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> S;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> KV;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> IO;

struct Params
{
	uint a0, a1, a2, a3;
	uint a4, a5, a6, a7;
	uint a8, a9, a10, a11;
	uint a12, a13, a14, a15;
};
[[vk::push_constant]] ConstantBuffer<Params> p;

groupshared float partials[128];

float reduceGroup(uint lane, float value, bool useMax)
{
	partials[lane] = value;
	GroupMemoryBarrierWithGroupSync();
	[unroll]
	for (uint stride = 64; stride > 0; stride >>= 1)
	{
		if (lane < stride)
		{
			float other = partials[lane + stride];
			value = useMax ? max(value, other) : value + other;
			partials[lane] = value;
		}
		GroupMemoryBarrierWithGroupSync();
	}
	float result = partials[0];
	// No lane can reuse partials until every lane has read the result.
	GroupMemoryBarrierWithGroupSync();
	return result;
}

// Q8 blocks: f32 scale followed by 32 signed bytes, low byte first.
// Shift the selected byte into the sign position before sign-extending it.
float unpackByte(uint word, uint index)
{
	return float(asint(word << (24 - 8 * index)) >> 24);
}

// [embeddingW, dstS, hidden]
[shader("compute")]
[numthreads(128, 1, 1)]
void embed(uint3 tid : SV_DispatchThreadID)
{
	uint hidden = p.a2;
	if (tid.x >= hidden) return;
	uint blockStart = p.a0 + (IO[tid.y] * (hidden / 32) + tid.x / 32) * 9;
	uint word = W[blockStart + 1 + (tid.x / 4) % 8];
	S[p.a1 + tid.y * hidden + tid.x] = asfloat(W[blockStart]) * unpackByte(word, tid.x % 4);
}

// [srcS, gainW, dstS, hidden, epsilonBits]
[shader("compute")]
[numthreads(128, 1, 1)]
void norm(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint hidden = p.a3;
	uint src = p.a0 + gid.y * hidden;
	uint dst = p.a2 + gid.y * hidden;
	float squares = 0.0f;
	for (uint col = lane; col < hidden; col += 128)
	{
		float x = S[src + col];
		squares += x * x;
	}
	float mean = reduceGroup(lane, squares, false) / float(hidden);
	float inv = rsqrt(mean + asfloat(p.a4));
	for (uint col = lane; col < hidden; col += 128)
		S[dst + col] = S[src + col] * inv * asfloat(W[p.a1 + col]);
}

// [srcS, matrixW, dstS, cols, rows, mode]
[shader("compute")]
[numthreads(128, 1, 1)]
void project(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint cols = p.a3;
	uint rows = p.a4;
	uint row = gid.x * 4 + lane / 32;
	uint localLane = lane % 32;
	float sum = 0.0f;
	if (row < rows)
	{
		uint weights = p.a1 + row * (cols / 32) * 9;
		uint src = p.a0 + gid.y * cols;
		// Each team consumes four blocks at a time, one packed word per lane.
		for (uint i = localLane; i < cols / 4; i += 32)
		{
			uint blockStart = weights + (i / 8) * 9;
			uint word = W[blockStart + 1 + i % 8];
			float4 q = float4(unpackByte(word, 0), unpackByte(word, 1),
				unpackByte(word, 2), unpackByte(word, 3));
			uint x = src + i * 4;
			float4 v = float4(S[x], S[x + 1], S[x + 2], S[x + 3]);
			sum += asfloat(W[blockStart]) * dot(q, v);
		}
	}

	// Four independent reductions. Tail teams still join every workgroup barrier.
	partials[lane] = sum;
	[unroll]
	for (uint stride = 16; stride > 0; stride >>= 1)
	{
		GroupMemoryBarrierWithGroupSync();
		if (localLane < stride)
		{
			sum += partials[lane + stride];
			partials[lane] = sum;
		}
	}
	if (localLane != 0 || row >= rows) return;
	uint index = gid.y * rows + row;
	if (p.a5 == 2) IO[index] = asuint(sum);
	else if (p.a5 == 1) S[p.a2 + index] += sum;
	else S[p.a2 + index] = sum;
}

// [qkvS, cosW, sinW, hidden, kvWidth, headDim, pos, layerBase, kvStride]
[shader("compute")]
[numthreads(128, 1, 1)]
void rotate(uint3 tid : SV_DispatchThreadID)
{
	uint hidden = p.a3;
	uint kvWidth = p.a4;
	if (tid.x >= (hidden + kvWidth) / 2) return;
	uint headDim = p.a5;
	uint halfDim = headDim / 2;
	uint pos = p.a6 + tid.y;
	// Pair each coordinate in the first half of a Q or K head with the second half.
	uint coord = tid.x % halfDim;
	uint col = (tid.x / halfDim) * headDim + coord;
	uint src = p.a0 + tid.y * (hidden + 2 * kvWidth) + col;
	uint angle = pos * halfDim + coord;
	float c = asfloat(W[p.a1 + angle]);
	float s = asfloat(W[p.a2 + angle]);
	float x = S[src];
	float y = S[src + halfDim];
	float first = x * c - y * s;
	float second = x * s + y * c;
	if (col < hidden)
	{
		S[src] = first;
		S[src + halfDim] = second;
	}
	else
	{
		uint key = pos * p.a8 + p.a7 + (col - hidden);
		KV[key] = first;
		KV[key + halfDim] = second;
		KV[key + kvWidth] = S[src + kvWidth];
		KV[key + kvWidth + halfDim] = S[src + kvWidth + halfDim];
	}
}

groupshared float queryVector[128];

// [qkvS, dstS, scoresS, hidden, kvWidth, headDim, pos, layerBase, kvStride, maxPos]
[shader("compute")]
[numthreads(128, 1, 1)]
void attend(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint hidden = p.a3;
	uint kvWidth = p.a4;
	uint headDim = p.a5;
	uint visible = p.a6 + gid.y + 1;
	uint head = gid.x;
	uint kvHead = head / (hidden / kvWidth);
	uint key = p.a7 + kvHead * headDim;
	uint scores = p.a2 + (gid.y * (hidden / headDim) + head) * p.a9;
	uint query = p.a0 + gid.y * (hidden + 2 * kvWidth) + head * headDim;
	if (lane < headDim) queryVector[lane] = S[query + lane];
	GroupMemoryBarrierWithGroupSync();

	float scale = rsqrt(float(headDim));
	float peak = -3.402823466e38f;
	for (uint row = lane; row < visible; row += 128)
	{
		uint start = row * p.a8 + key;
		float score = 0.0f;
		for (uint i = 0; i < headDim; ++i)
			score += queryVector[i] * KV[start + i];
		score *= scale;
		S[scores + row] = score;
		peak = max(peak, score);
	}
	peak = reduceGroup(lane, peak, true);
	float denominator = 0.0f;
	for (uint row = lane; row < visible; row += 128)
	{
		float numerator = exp(S[scores + row] - peak);
		S[scores + row] = numerator;
		denominator += numerator;
	}
	denominator = reduceGroup(lane, denominator, false);
	// Score ownership changes from one lane per position to all lanes reading all positions.
	DeviceMemoryBarrierWithGroupSync();
	if (lane < headDim)
	{
		uint value = key + kvWidth + lane;
		float sum = 0.0f;
		for (uint row = 0; row < visible; ++row)
			sum += S[scores + row] * KV[row * p.a8 + value];
		S[p.a1 + gid.y * hidden + head * headDim + lane] = sum / denominator;
	}
}

// [gateUpS, dstS, intermediate]
[shader("compute")]
[numthreads(128, 1, 1)]
void activate(uint3 tid : SV_DispatchThreadID)
{
	uint width = p.a2;
	if (tid.x >= width) return;
	uint src = p.a0 + tid.y * (2 * width) + tid.x;
	float gate = S[src];
	S[p.a1 + tid.y * width + tid.x] = gate / (1.0f + exp(-gate)) * S[src + width];
}

// [vocab]
[shader("compute")]
[numthreads(128, 1, 1)]
void logprobs(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint vocab = p.a0;
	uint start = gid.y * vocab;
	float peak = -3.402823466e38f;
	for (uint i = lane; i < vocab; i += 128)
		peak = max(peak, asfloat(IO[start + i]));
	peak = reduceGroup(lane, peak, true);
	float sum = 0.0f;
	for (uint i = lane; i < vocab; i += 128)
		sum += exp(asfloat(IO[start + i]) - peak);
	float logSum = log(reduceGroup(lane, sum, false));
	for (uint i = lane; i < vocab; i += 128)
		IO[start + i] = asuint((asfloat(IO[start + i]) - peak) - logSum);
}
