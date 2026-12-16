// One unpadded sequence. Matrices are row-major; only model parameters use half storage.
StructuredBuffer<float> src;
RWStructuredBuffer<float> dst;
uniform uint rows;
uniform uint width;

StructuredBuffer<uint> ids;
StructuredBuffer<half> wordTable;
StructuredBuffer<half> positionTable;
StructuredBuffer<half> typeTable;
uniform uint positionOffset;

[shader("compute")]
[numthreads(128, 1, 1)]
void lookup(uint3 tid : SV_DispatchThreadID)
{
	if (tid.x >= width || tid.y >= rows) return;
	uint wordIndex = ids[tid.y] * width + tid.x;
	uint positionIndex = (tid.y + positionOffset) * width + tid.x;
	dst[tid.y * width + tid.x] = float(wordTable[wordIndex])
		+ float(positionTable[positionIndex]) + float(typeTable[tid.x]);
}

// One 128-thread group per reduction, independent of the device's subgroup size.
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
	// Every lane must finish reading before the next reduction reuses partials.
	GroupMemoryBarrierWithGroupSync();
	return result;
}

StructuredBuffer<float> residual;
StructuredBuffer<half> gamma;
StructuredBuffer<half> beta;
uniform uint addResidual;
uniform float epsilon;

groupshared float rowValues[1024];

[shader("compute")]
[numthreads(128, 1, 1)]
void normalizeRows(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	uint rowStart = gid.y * width;
	float sum = 0.0f;
	for (uint col = lane; col < width; col += 128)
	{
		float x = src[rowStart + col];
		if (addResidual != 0) x += residual[rowStart + col];
		rowValues[col] = x;
		sum += x;
	}

	// Center first to avoid cancellation in E[x^2] - E[x]^2.
	float invWidth = 1.0f / float(width);
	float mean = reduceGroup(lane, sum, false) * invWidth;
	float squares = 0.0f;
	for (uint col = lane; col < width; col += 128)
	{
		float centered = rowValues[col] - mean;
		rowValues[col] = centered;
		squares += centered * centered;
	}
	float invStd = rsqrt(reduceGroup(lane, squares, false) * invWidth + epsilon);
	for (uint col = lane; col < width; col += 128)
		dst[rowStart + col] = rowValues[col] * invStd * float(gamma[col]) + float(beta[col]);
}

StructuredBuffer<half> weights;
StructuredBuffer<half> bias;
uniform uint columns;
uniform uint activation;

float gelu(float x)
{
	// Standard GELU = x * Phi(x). Approximate the normal tail directly (A&S 26.2.17)
	// so negative inputs don't lose precision and Vulkan doesn't need an erf intrinsic.
	float t = 1.0f / (1.0f + 0.2316419f * abs(x));
	float poly = t * (0.319381530f + t * (-0.356563782f + t * (1.781477937f
		+ t * (-1.821255978f + t * 1.330274429f))));
	float tail = 0.3989422804f * exp(-0.5f * x * x) * poly;
	return x * (x < 0.0f ? tail : 1.0f - tail);
}

groupshared float inputTile[16][16];
groupshared float weightTile[16][16];

[shader("compute")]
[numthreads(16, 16, 1)]
void dense(uint3 tid : SV_DispatchThreadID, uint3 localId : SV_GroupThreadID)
{
	bool valid = tid.y < rows && tid.x < columns;
	float sum = 0.0f;
	for (uint start = 0; start < width; start += 16)
	{
		// Even threads outside the output rectangle supply elements to their peers.
		uint inputCol = start + localId.x;
		uint weightRow = start + localId.y;
		float a = 0.0f;
		float b = 0.0f;
		if (tid.y < rows && inputCol < width) a = src[tid.y * width + inputCol];
		if (tid.x < columns && weightRow < width) b = float(weights[weightRow * columns + tid.x]);
		inputTile[localId.y][localId.x] = a;
		weightTile[localId.y][localId.x] = b;
		GroupMemoryBarrierWithGroupSync();
		if (valid)
		{
			[unroll]
			for (uint k = 0; k < 16; ++k)
				sum += inputTile[localId.y][k] * weightTile[k][localId.x];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (!valid) return;
	sum += float(bias[tid.x]);
	if (activation == 1)
		sum = 0.5f * sum * (1.0f + tanh(0.7978845608f * sum * (1.0f + 0.044715f * sum * sum)));
	else if (activation == 2)
		sum = gelu(sum);
	dst[tid.y * columns + tid.x] = sum;
}

uniform uint headSize;
groupshared float queryVector[128];
groupshared float scores[512];

[shader("compute")]
[numthreads(128, 1, 1)]
void attention(uint lane : SV_GroupIndex, uint3 gid : SV_GroupID)
{
	// Each row contains [all Q heads | all K heads | all V heads].
	uint pitch = 3 * width;
	uint headStart = gid.z * headSize;
	if (lane < headSize) queryVector[lane] = src[gid.y * pitch + headStart + lane];
	GroupMemoryBarrierWithGroupSync();

	float scale = rsqrt(float(headSize));
	float peak = -3.402823466e38f;
	for (uint row = lane; row < rows; row += 128)
	{
		uint keyStart = row * pitch + width + headStart;
		float score = 0.0f;
		for (uint k = 0; k < headSize; ++k)
			score += queryVector[k] * src[keyStart + k];
		score *= scale;
		scores[row] = score;
		peak = max(peak, score);
	}
	peak = reduceGroup(lane, peak, true);
	float denominator = 0.0f;
	for (uint row = lane; row < rows; row += 128)
	{
		float numerator = exp(scores[row] - peak);
		scores[row] = numerator;
		denominator += numerator;
	}
	denominator = reduceGroup(lane, denominator, false);
	if (lane < headSize)
	{
		uint valueCol = 2 * width + headStart + lane;
		float sum = 0.0f;
		for (uint row = 0; row < rows; ++row)
			sum += scores[row] * src[row * pitch + valueCol];
		dst[gid.y * width + headStart + lane] = sum / denominator;
	}
}

uniform uint meanPool;

[shader("compute")]
[numthreads(128, 1, 1)]
void pool(uint lane : SV_GroupIndex)
{
	float squares = 0.0f;
	for (uint col = lane; col < width; col += 128)
	{
		float x = src[col];
		if (meanPool != 0)
		{
			for (uint row = 1; row < rows; ++row)
				x += src[row * width + col];
			x /= float(rows);
		}
		rowValues[col] = x;
		squares += x * x;
	}
	float invNorm = rsqrt(max(reduceGroup(lane, squares, false), 1.0e-24f));
	for (uint col = lane; col < width; col += 128)
		dst[col] = rowValues[col] * invNorm;
}
