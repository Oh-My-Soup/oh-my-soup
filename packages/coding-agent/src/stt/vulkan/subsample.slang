// Conv 0 + ReLU + depthwise conv 2. A 4x4 output tile needs a 9x9 tile
// of conv 0. Keep it local instead of spilling 256 channels at half rate.
groupshared float subsampleTile[81][8];

[shader("compute")]
[numthreads(128, 1, 1)]
void subsampleFront(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
	// dst, W0, b0, W2, b2, frames, rows1, bins1, rows2, bins2, pad, drop
	uint localChannel = lane % 8;
	uint channel = group.x * 8 + localChannel;
	uint pixel = lane / 8;
	uint pad = p.a10;
	uint firstRow = (group.z * 4 + p.a11) * 2 - pad;
	uint firstBin = group.y * 8 - pad;
	float bias = weight(p.a2, channel);
	float taps[9];
	[unroll]
	for (uint k = 0; k < 9; ++k) taps[k] = weight(p.a1, channel * 9 + k);

	for (uint cell = pixel; cell < 81; cell += 16)
	{
		uint row = firstRow + cell / 9;
		uint bin = firstBin + cell % 9;
		float value = 0.0f;
		// Unsigned bounds also exclude the leading zero padding. Pad after
		// the activation: padded conv 0 cells must not acquire its bias.
		if (row < p.a6 && bin < p.a7)
		{
			float sum = 0.0f;
			[unroll]
			for (uint y = 0; y < 3; ++y)
			{
				uint t = row * 2 + y - pad;
				[unroll]
				for (uint x = 0; x < 3; ++x)
				{
					uint f = bin * 2 + x - pad;
					if (t < p.a5 && f < 128) sum += IO[t * 128 + f] * taps[y * 3 + x];
				}
			}
			value = max(0.0f, sum + bias);
		}
		subsampleTile[cell][localChannel] = value;
	}
	GroupMemoryBarrierWithGroupSync();

	uint outRow = group.z * 4 + pixel / 4;
	uint outBin = group.y * 4 + pixel % 4;
	if (outRow >= p.a8 || outBin >= p.a9) return;
	uint origin = (pixel / 4 * 9 + pixel % 4) * 2;
	float sum = 0.0f;
	[unroll]
	for (uint k = 0; k < 9; ++k)
		sum += subsampleTile[origin + k / 3 * 9 + k % 3][localChannel] * weight(p.a3, channel * 9 + k);
	S[p.a0 + (outRow * p.a9 + outBin) * 256 + channel] = sum + weight(p.a4, channel);
}

// Pointwise conv 3 was a linear on [time, bin, channel]. Apply its bias
// and ReLU while gathering the 3x3 receptive field of depthwise conv 5.
[shader("compute")]
[numthreads(128, 1, 1)]
void subsampleDepth(uint3 tid : SV_DispatchThreadID)
{
	// src, dst, b3, W5, b5, rows2, bins2, bins3, pad, drop
	uint channel = tid.x;
	float bias = weight(p.a2, channel);
	float sum = 0.0f;
	[unroll]
	for (uint y = 0; y < 3; ++y)
	{
		// Both src and dst start at the first retained row: 2*(t+drop)-drop.
		uint row = tid.z * 2 + p.a9 + y - p.a8;
		[unroll]
		for (uint x = 0; x < 3; ++x)
		{
			uint bin = tid.y * 2 + x - p.a8;
			if (row < p.a5 && bin < p.a6)
			{
				float value = S[p.a0 + (row * p.a6 + bin) * 256 + channel];
				sum += max(0.0f, value + bias) * weight(p.a3, channel * 9 + y * 3 + x);
			}
		}
	}
	S[p.a1 + (tid.z * p.a7 + tid.y) * 256 + channel] = sum + weight(p.a4, channel);
}

// Fuse conv 6 bias + ReLU with the graph's [time, channel, bin] flatten.
// A tile spans all 16 (offline) or 17 (streaming) bins of 32 channels.
groupshared float subsampleColumns[32][17];

[shader("compute")]
[numthreads(128, 1, 1)]
void subsampleFlatten(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
	// src, dst, b6, bins3
	uint bins = p.a3;
	uint base = group.y * bins * 256;
	uint first = group.x * 32;
	for (uint i = lane; i < bins * 32; i += 128)
	{
		uint bin = i / 32;
		uint channel = first + i % 32;
		float value = S[p.a0 + base + bin * 256 + channel];
		subsampleColumns[i % 32][bin] = max(0.0f, value + weight(p.a2, channel));
	}
	GroupMemoryBarrierWithGroupSync();
	for (uint i = lane; i < bins * 32; i += 128)
		S[p.a1 + base + first * bins + i] = subsampleColumns[i / bins][i % bins];
}

[shader("compute")]
[numthreads(128, 1, 1)]
void subsampleBias(uint3 tid : SV_DispatchThreadID)
{
	S[p.a0 + tid.y * 1024 + tid.x] += weight(p.a1, tid.x);
}
