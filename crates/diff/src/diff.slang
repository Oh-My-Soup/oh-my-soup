// Data: (byte offset, side:1 | file:15 | length:16) per token, then packed bytes.
// Work: zero-initialized hash slots, then optional (old count, new count) per token.
[[vk::binding(0, 0)]] StructuredBuffer<uint> Data;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> Work;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> Totals;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> IO;

struct Params
{
	uint tokens, slots, score;
};
[[vk::push_constant]] ConstantBuffer<Params> p;

// Read 1..4 bytes. Load the second word only if this token crosses the
// boundary, and mask out adjacent tokens or padding in the last word.
uint readChunk(uint offset, uint remaining)
{
	uint index = 2 * p.tokens + offset / 4;
	uint start = offset & 3;
	uint count = min(remaining, 4u);
	uint bits = Data[index] >> (8 * start);
	if (start + count > 4)
		bits |= Data[index + 1] << (8 * (4 - start));
	return bits & (0xffffffffu >> (8 * (4 - count)));
}

uint hashToken(uint offset, uint key)
{
	// Salt by file and exact byte length, not old/new side. Avalanche the
	// word-wise FNV accumulator before taking the low bits as a table index.
	uint size = key & 0xffffu;
	uint h = (2166136261u ^ key) * 16777619u;
	for (uint i = 0; i < size; i += 4)
		h = (h ^ readChunk(offset + i, size - i)) * 16777619u;
	h ^= h >> 16;
	h *= 0x85ebca6bu;
	h ^= h >> 13;
	h *= 0xc2b2ae35u;
	return h ^ (h >> 16);
}

uint tokenKey(uint i)
{
	return Data[2 * i + 1] & 0x7fffffffu;
}

bool equalToken(uint offset, uint key, uint other)
{
	if (key != tokenKey(other)) return false;
	uint src = Data[2 * other];
	uint size = key & 0xffffu;
	for (uint i = 0; i < size; i += 4)
	{
		if (readChunk(offset + i, size - i) != readChunk(src + i, size - i))
			return false;
	}
	return true;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void matchTokens(uint3 tid : SV_DispatchThreadID)
{
	uint i = tid.x;
	if (i >= p.tokens) return;
	uint offset = Data[2 * i];
	uint meta = Data[2 * i + 1];
	uint key = meta & 0x7fffffffu;
	uint h = hashToken(offset, key);
	uint slot = h & (p.slots - 1);
	uint step = (h >> 16) | 1u;
	// Publish a one-based index (up to 2^20) and fingerprint atomically.
	// Slots never move; comparing against immutable Data needs no spin wait.
	uint tag = h & 0xffe00000u;
	for (uint attempt = 0; attempt < 64; ++attempt)
	{
		uint prior;
		InterlockedCompareExchange(Work[slot], 0u, tag | (i + 1), prior);
		uint owner = i;
		if (prior != 0)
		{
			owner = (prior & 0x1fffffu) - 1;
			if ((prior & 0xffe00000u) != tag || !equalToken(offset, key, owner))
			{
				slot = (slot + step) & (p.slots - 1);
				continue;
			}
		}
		IO[i] = owner;
		if (p.score != 0)
			InterlockedAdd(Work[p.slots + 2 * owner + (meta >> 31)], 1u);
		return;
	}
	IO[i] = 0xffffffffu; // Host rejects this entire batch on probe exhaustion.
}

// Counts are complete after the dispatch barrier. Aggregate the leading
// file locally; only groups crossing file boundaries need extra global adds.
groupshared uint subtotal;

[shader("compute")]
[numthreads(128, 1, 1)]
void sumMatches(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
	uint firstFile = tokenKey(tid.x - lane) >> 16;
	if (lane == 0) subtotal = 0;
	GroupMemoryBarrierWithGroupSync();
	if (tid.x < p.tokens)
	{
		uint index = p.slots + 2 * tid.x;
		uint common = min(Work[index], Work[index + 1]);
		if (common != 0)
		{
			uint key = tokenKey(tid.x);
			uint file = key >> 16;
			uint bytes = common * (key & 0xffffu);
			if (file == firstFile) InterlockedAdd(subtotal, bytes);
			else InterlockedAdd(Totals[file], bytes);
		}
	}
	GroupMemoryBarrierWithGroupSync();
	if (lane == 0 && subtotal != 0) InterlockedAdd(Totals[firstFile], subtotal);
}
