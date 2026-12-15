// [embedding weights, token, destination, hidden size]
[shader("compute")]
[numthreads(128, 1, 1)]
void predictionEmbed(uint3 tid : SV_DispatchThreadID)
{
	if (tid.x < p.a3) S[p.a2 + tid.x] = weight(p.a0, p.a1 * p.a3 + tid.x);
}

// DynamicQuantizeLSTM stores input and recurrent projections in ONNX IOFC order.
// [XW then HR, bias, hidden then cell, hidden size, initial step]
float predictionGate(uint i)
{
	uint gates = 4 * p.a3;
	float value = S[p.a0 + i];
	if (p.a4 == 0) value += S[p.a0 + gates + i];
	return value + (weight(p.a1, i) + weight(p.a1, i + gates));
}

[shader("compute")]
[numthreads(128, 1, 1)]
void predictionLstm(uint3 tid : SV_DispatchThreadID)
{
	uint i = tid.x;
	uint h = p.a3;
	if (i >= h) return;
	float3 iof = float3(predictionGate(i), predictionGate(i + h), predictionGate(i + 2 * h));
	iof = 1.0f / (1.0f + exp(-iof));
	float candidate = tanh(predictionGate(i + 3 * h));
	float cell = iof.x * candidate;
	if (p.a4 == 0) cell += iof.z * S[p.a2 + h + i];
	S[p.a2 + h + i] = cell;
	S[p.a2 + i] = iof.y * tanh(cell);
}

// [encoder row, prediction, encoder bias, prediction bias, destination, joint size]
[shader("compute")]
[numthreads(128, 1, 1)]
void joinerRelu(uint3 tid : SV_DispatchThreadID)
{
	uint i = tid.x;
	if (i >= p.a5) return;
	float enc = S[p.a0 + i] + weight(p.a2, i);
	float pred = S[p.a1 + i] + weight(p.a3, i);
	S[p.a4 + i] = max(0.0f, enc + pred);
}

// Return one (score, token) per group instead of reading the whole vocabulary
// through host memory. TDT duration logits follow the pairs, outside token argmax.
groupshared float2 joinerBest[128];

// [logits, bias, vocabulary including blank, duration count, duration IO offset]
[shader("compute")]
[numthreads(128, 1, 1)]
void joinerScores(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	if (tid.x < p.a3)
	{
		uint d = p.a2 + tid.x;
		IO[p.a4 + tid.x] = S[p.a0 + d] + weight(p.a1, d);
	}
	float score = asfloat(0xff800000u);
	if (tid.x < p.a2) score = S[p.a0 + tid.x] + weight(p.a1, tid.x);
	float2 best = float2(score, float(tid.x));
	joinerBest[lane] = best;
	GroupMemoryBarrierWithGroupSync();
	[unroll]
	for (uint stride = 64; stride > 0; stride >>= 1)
	{
		if (lane < stride)
		{
			float2 other = joinerBest[lane + stride];
			if (other.x > best.x || (other.x == best.x && other.y < best.y)) best = other;
			joinerBest[lane] = best;
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (lane == 0)
	{
		IO[2 * gid.x] = best.x;
		IO[2 * gid.x + 1] = best.y;
	}
}
