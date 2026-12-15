// Both FastConformers use 1024 channels, eight 128-wide heads and 9-tap convolutions.
// Activations stay token-major, including the convolution and attention caches.
static const uint encWidth = 1024;
static const uint encHistory = 70;
static const uint encTaps = 8;
static const uint encStateStride = (2 * encHistory + encTaps) * encWidth;

// [dst, first row in the position table, row of distance zero]
// The ONNX Constant descends from +4999 to -4999. Store the needed distances
// in ascending order instead, so attention can address query - key directly.
[shader("compute")]
[numthreads(128, 1, 1)]
void encPositions(uint3 tid : SV_DispatchThreadID)
{
	float distance = float(int(p.a1 + tid.y) - int(p.a2));
	float phase = distance * exp(float(2 * tid.x) * (-9.210340371976184f / 1024.0f));
	uint dst = p.a0 + tid.y * encWidth + 2 * tid.x;
	sincos(phase, S[dst], S[dst + 1]);
}

float encSwish(float x)
{
	return x / (1.0f + exp(-x));
}

groupshared float encPartial[128];

float encReduce(uint lane, float x, bool maximum)
{
	encPartial[lane] = x;
	GroupMemoryBarrierWithGroupSync();
	[unroll]
	for (uint stride = 64; stride > 0; stride >>= 1)
	{
		if (lane < stride)
		{
			float other = encPartial[lane + stride];
			x = maximum ? max(x, other) : x + other;
			encPartial[lane] = x;
		}
		GroupMemoryBarrierWithGroupSync();
	}
	float result = encPartial[0];
	GroupMemoryBarrierWithGroupSync();
	return result;
}

// [src, dst, gamma, beta, mode, update, residual dst]
// Fuse each residual addition into the following LayerNormalization. Mode 1
// is a half FFN step, 2 a full step, 3 the live depthwise norm + SiLU.
[shader("compute")]
[numthreads(128, 1, 1)]
void encNorm(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
	uint start = group.x * encWidth + lane;
	float values[8];
	float sum = 0.0f;
	[unroll]
	for (uint i = 0; i < 8; ++i)
	{
		uint index = start + 128 * i;
		float x = S[p.a0 + index];
		if (p.a4 == 1 || p.a4 == 2)
		{
			x += (p.a4 == 1 ? 0.5f : 1.0f) * S[p.a5 + index];
			if (p.a6 != p.a1) S[p.a6 + index] = x;
		}
		values[i] = x;
		sum += x;
	}
	float mean = encReduce(lane, sum, false) / 1024.0f;
	float squares = 0.0f;
	[unroll]
	for (uint i = 0; i < 8; ++i)
	{
		values[i] -= mean;
		squares += values[i] * values[i];
	}
	float invStd = rsqrt(encReduce(lane, squares, false) / 1024.0f + 1e-5f);
	[unroll]
	for (uint i = 0; i < 8; ++i)
	{
		uint col = lane + 128 * i;
		float y = values[i] * invStd * asfloat(W[p.a2 + 3 + col]) + asfloat(W[p.a3 + 3 + col]);
		S[p.a1 + start + 128 * i] = p.a4 == 3 ? encSwish(y) : y;
	}
}

[shader("compute")]
[numthreads(128, 1, 1)]
void encSilu(uint3 tid : SV_DispatchThreadID)
{
	uint i = p.a0 + tid.x;
	S[i] = encSwish(S[i]);
}

uint encKeyRow(uint key, uint current, uint history, uint cached, uint first)
{
	if (key < cached) return history + ((first + key) % encHistory) * encWidth;
	return current + (key - cached) * encWidth;
}

// A workgroup owns one query/head. Eight lanes cooperate per score, then
// switch to one lane per output channel. 384 covers the 375-row batch cap;
// pad the partials' stride to avoid bank conflicts across the eight lanes.
groupshared float encContent[128];
groupshared float encRelative[128];
groupshared float encDotParts[8][385];
groupshared float encScores[384];

// [query (in/out), key, value, positions starting at 1-rows, bias U, bias V,
//  cached rows, current rows, layer cache, cursor]
[shader("compute")]
[numthreads(128, 1, 1)]
void encAttention(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
	uint head = group.x * 128;
	uint query = group.y;
	uint q = p.a0 + query * encWidth + head + lane;
	float x = S[q];
	encContent[lane] = x + asfloat(W[p.a4 + 3 + head + lane]);
	encRelative[lane] = x + asfloat(W[p.a5 + 3 + head + lane]);
	GroupMemoryBarrierWithGroupSync();

	// Both live queries are in the same two-frame chunk. They see that
	// entire chunk and up to 35 previous chunks. Omit masked keys entirely.
	uint cached = p.a6;
	uint count = cached + p.a7;
	uint first = 0;
	if (cached != 0) first = (uint(S[p.a9]) + encHistory - cached) % encHistory;
	uint part = lane % 8;
	for (uint k = lane / 8; k < count; k += 16)
	{
		uint key = encKeyRow(k, p.a1, p.a8, cached, first) + head;
		// Equivalent to the graph's left pad, reshape, slice and relative shift.
		uint pos = p.a3 + (count - 1 + query - k) * encWidth + head;
		float content = 0.0f;
		float relative = 0.0f;
		[unroll]
		for (uint i = 0; i < 128; i += 8)
		{
			uint col = i + part;
			content += encContent[col] * S[key + col];
			relative += encRelative[col] * S[pos + col];
		}
		encDotParts[part][k] = content + relative;
	}
	GroupMemoryBarrierWithGroupSync();

	float high = -3.402823466e+38f;
	for (uint k = lane; k < count; k += 128)
	{
		float score = 0.0f;
		[unroll]
		for (uint i = 0; i < 8; ++i) score += encDotParts[i][k];
		score *= 0.08838834764831845f; // 1/sqrt(128)
		encScores[k] = score;
		high = max(high, score);
	}
	high = encReduce(lane, high, true);
	float sum = 0.0f;
	for (uint k = lane; k < count; k += 128)
	{
		float probability = exp(encScores[k] - high);
		encScores[k] = probability;
		sum += probability;
	}
	float invSum = 1.0f / encReduce(lane, sum, false);
	float result = 0.0f;
	for (uint k = 0; k < count; ++k)
	{
		uint value = encKeyRow(k, p.a2, p.a8 + encHistory * encWidth, cached, first);
		result += encScores[k] * S[value + head + lane];
	}
	S[q] = result * invSum;
}

// [pointwise projection, dst]
[shader("compute")]
[numthreads(128, 1, 1)]
void encGlu(uint3 tid : SV_DispatchThreadID)
{
	uint src = p.a0 + tid.y * (2 * encWidth) + tid.x;
	S[p.a1 + tid.y * encWidth + tid.x] = S[src] / (1.0f + exp(-S[src + encWidth]));
}

// [GLU, dst, kernel, folded bias, rows, layer cache, cursor (zero offline)]
[shader("compute")]
[numthreads(128, 1, 1)]
void encDepth(uint3 tid : SV_DispatchThreadID)
{
	uint col = tid.x;
	float sum = 0.0f;
	if (p.a6 != 0)
	{
		// Causal Nemotron reads the previous eight GLU rows, initially zero.
		uint cursor = uint(S[p.a6]);
		uint history = p.a5 + 2 * encHistory * encWidth;
		LinearTensor kernel = linearTensor(p.a2);
		[unroll]
		for (uint tap = 0; tap <= encTaps; ++tap)
		{
			uint t = tid.y + tap;
			uint src = t < encTaps ? history + ((cursor + t) % encTaps) * encWidth : p.a0 + (t - encTaps) * encWidth;
			sum += S[src + col] * linearElement(kernel, col * 9 + tap);
		}
	}
	else
	{
		// Parakeet pads four rows on each side and folds BatchNorm into Conv.
		[unroll]
		for (uint tap = 0; tap <= encTaps; ++tap)
		{
			uint t = tid.y + tap;
			if (t >= 4 && t < p.a4 + 4)
				sum += S[p.a0 + (t - 4) * encWidth + col] * asfloat(W[p.a2 + 3 + col * 9 + tap]);
		}
		sum = encSwish(sum + asfloat(W[p.a3 + 3 + col]));
	}
	S[p.a1 + tid.y * encWidth + col] = sum;
}

groupshared uint encWriteSlot;

// [staged K/V/GLU, state, cursors, rows, words per staged tensor]
// Commit only after all queries and taps have read the oldest rows. One
// workgroup owns each layer's two rings; 280 is lcm(70, 8).
[shader("compute")]
[numthreads(128, 1, 1)]
void encCommit(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
	if (lane == 0)
	{
		uint addr = p.a2 + group.x;
		encWriteSlot = uint(S[addr]);
		S[addr] = float((encWriteSlot + p.a3) % 280);
	}
	GroupMemoryBarrierWithGroupSync();
	uint base = p.a1 + group.x * encStateStride;
	for (uint row = 0; row < p.a3; ++row)
	{
		uint slot = encWriteSlot + row;
		uint dst = base + (slot % encHistory) * encWidth;
		uint conv = base + (2 * encHistory + slot % encTaps) * encWidth;
		uint src = p.a0 + group.x * 3 * p.a4 + row * encWidth;
		[unroll]
		for (uint i = 0; i < encWidth; i += 128)
		{
			uint col = lane + i;
			S[dst + col] = S[src + col];
			S[dst + encHistory * encWidth + col] = S[src + p.a4 + col];
			S[conv + col] = S[src + 2 * p.a4 + col];
		}
	}
}
