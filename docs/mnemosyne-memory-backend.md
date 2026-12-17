# Mnemopi memory backend

Oh My Soup can use `@oh-my-soup/pi-mnemopi` as a local long-term memory backend.

Set:

```yaml
memory:
   backend: mnemopi
```

Example:

```yaml
memory:
   backend: mnemopi
mnemopi:
   scoping: per-project-tagged
```

With this backend enabled, the coding agent:

1. Opens one or more local Mnemopi SQLite databases according to the configured bank scoping.
2. Recalls relevant memories into a `<memories>` block for the first model turn of a session and refreshes the base prompt if recall happens from the `agent_start` listener.
3. Retains completed conversation turns into the retain bank after agent turns, no more often than `mnemopi.retainEveryNTurns`.
4. Adds recalled memory as extra compaction context when compaction asks the memory backend for `preCompactionContext`.
5. Uses the normal `/memory view`, `/memory stats`, `/memory diagnose`, `/memory clear`, and `/memory enqueue` commands through the shared memory backend interface.

Recalled memory is background context, not instructions. Current user messages and tool output take precedence when they conflict.

## Agent tools

Selecting Mnemopi makes `recall` available directly. With `tools.xdev` on, the other memory tools below mount as devices by default:

- `recall` — search scoped memories. Results are previews and include memory IDs.
- `retain` — store durable facts explicitly.
- `reflect` — synthesize an answer across recalled memories.
- `memory_edit` — `update`, `forget`, or `invalidate` an editable memory by ID. Fact-table rows are read-only.

Read the full content and metadata for a recalled result with `read memory://<memory-id>` before replacing it; clipped recall previews are not safe update payloads. The optional `learn` tool is also able to retain into Mnemopi when `autolearn.enabled: true`.

The first-turn recall is part of the transcript's history and is stored in the session file as a `memory_recall` entry. Resuming, switching to, or forking the session sends that block unchanged instead of recalling again, so the system prompt (and the provider prompt cache built on it) stays the same across processes. If a recalled memory was since deleted, invalidated, expired, or its recall preview changed (including by `/memory clear` or `memory_edit`), the next turn started from a prompt carries a one-time hidden note listing what changed; the original block is not rewritten. The session recalls afresh after a context reset, from a different memory database, and on a branch that edits the first prompt. Recalled text stays in the session file even after the memory is deleted from the store.

## Settings

| Setting                        | Default            | Description                                                                                                                                                                                                                                                                                                   |
| ------------------------------ | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `memory.backend`               | `off`              | Set to `mnemopi` to enable this backend.                                                                                                                                                                                                                                                                      |
| `mnemopi.dbPath`               | agent memories dir | Optional SQLite database path. A leading `~` is the home directory.                                                                                                                                                                                                                                           |
| `mnemopi.bank`                 | unset              | Optional shared bank base name passed to `Mnemopi`; the coding-agent wrapper scopes from this base according to `mnemopi.scoping`. Unset → shared bank `default`; per-project modes derive a project bank from the working-directory basename plus a stable hash of its absolute path.                        |
| `mnemopi.scoping`              | `per-project`      | Memory visibility mode: `global` = one shared bank, `per-project` = isolated project memory, `per-project-tagged` = project-local writes plus global recall visibility.                                                                                                                                       |
| `mnemopi.autoRecall`           | `true`             | Recall memory on the first turn of a session.                                                                                                                                                                                                                                                                 |
| `mnemopi.recallRelevance`      | `off`              | Asks the `judge` role if each memory the injection budget shows is relevant to the task, dropping any not answered `relevant` (`uncertain` included). `auto` judges only with a native backend, `on` with any model (an on-device judge may answer only some in 10 s). A failed check injects nothing.        |
| `mnemopi.autoRetain`           | `true`             | Retain completed turns automatically.                                                                                                                                                                                                                                                                         |
| `mnemopi.contradictionMode` | `active` | `active` applies evidence to recall, `shadow` counts proposed changes without filtering, `off` skips belief tracking and uses ordinary recall. |
| `mnemopi.escalateContradictions` | `true` | Allow one higher-reasoning review for an uncertain conflict in managed `smol` mode. Disable to avoid the additional review call. |
| `mnemopi.rewardMode` | `shadow` | Learn from tests, builds, typechecks and diagnostics matched to recent changes. `off` skips learning; `auto` permits controlled recall trials. |
| `mnemopi.polyphonicRecall`     | `false`            | Fuse the standard ranking by reciprocal rank with vector, graph, fact and temporal voices, so memories linked in the episodic graph (by `mnemopi.proactiveLinking` or consolidation) or through consolidated extracted facts surface without a keyword match. `MNEMOPI_POLYPHONIC_RECALL` overrides when set. |
| `mnemopi.enhancedRecall`       | `false`            | Cache recall results per query for up to 5 minutes. Entries are keyed on every recall option (limit, facts, channel, time, bank), similar queries only reuse entries with identical options, and any write to the bank drops the cache. `MNEMOPI_ENHANCED_RECALL` overrides when set.                         |
| `mnemopi.proactiveLinking`     | `false`            | Ingest new memories into the episodic graph and link them to related entities/memories as they are stored; `MNEMOPI_PROACTIVE_LINKING` overrides when set.                                                                                                                                                    |
| `mnemopi.retainEveryNTurns`    | `4`                | Minimum user turns between automatic retain writes.                                                                                                                                                                                                                                                           |
| `mnemopi.recallLimit`          | `8`                | Maximum recalled memories in the prompt block.                                                                                                                                                                                                                                                                |
| `mnemopi.recallContextTurns`   | `3`                | Prior user-bounded turns included in recall queries.                                                                                                                                                                                                                                                          |
| `mnemopi.recallMaxQueryChars`  | `4000`             | Maximum composed recall query length.                                                                                                                                                                                                                                                                         |
| `mnemopi.injectionTokenLimit`  | `5000`             | Approximate token budget for memory prompt injection.                                                                                                                                                                                                                                                         |
| `mnemopi.debug`                | `false`            | Enable debug logging for backend failures.                                                                                                                                                                                                                                                                    |
| `mnemopi.noEmbeddings`         | `false`            | Pass `noEmbeddings` to `Mnemopi` and force FTS-only recall.                                                                                                                                                                                                                                                   |
| `mnemopi.embeddingVariant`     | `en`               | Local embedding model variant: `en` = `BAAI/bge-base-en-v1.5` (768d), `multilingual` = `intfloat/multilingual-e5-large` (1024d). `mnemopi.embeddingModel`/`MNEMOPI_EMBEDDING_MODEL` override it; changing it rebuilds stored embeddings on the next writable start.                                           |
| `mnemopi.embeddingModel`       | variant default    | Explicit embedding model id; overrides `mnemopi.embeddingVariant`. Precedence: this setting > `MNEMOPI_EMBEDDING_MODEL` env > variant default; a blank or `null` setting counts as unset.                                                                                                                     |
| `mnemopi.embeddingApiUrl`      | env/default        | OpenAI-compatible embedding endpoint passed to `Mnemopi`.                                                                                                                                                                                                                                                     |
| `mnemopi.embeddingApiKey`      | env/default        | Embedding API key passed to `Mnemopi`; an environment variable name resolves to its value.                                                                                                                                                                                                                    |
| `mnemopi.embeddingQueryPrefix` | unset              | Text prepended to recall queries before embedding, for instruction-tuned embedders (Qwen3-Embedding, E5). Stored memories are embedded unchanged. `MNEMOPI_EMBEDDING_QUERY_PREFIX` applies when unset.                                                                                                        |
| `mnemopi.embeddingInputType`   | `false`            | Send `input_type` with embedding API requests: `query` for recall queries, `passage` for stored memories. NVIDIA NIM asymmetric embedders (NeMo Retriever, `nv-embedqa-*`) reject requests without it.                                                                                                        |
| `mnemopi.denseMinCosine`       | unset              | Cosine a memory needs to count as a vector-only recall hit. Unset → `0.5` for Qwen3 and Harrier embedders, `0.65` otherwise. `MNEMOPI_DENSE_MIN_COSINE` applies when unset; this setting wins over it. Non-finite and non-positive values are ignored; finite values above 1 are capped at `1`.                                                                                      |
| `mnemopi.llmMode`              | `smol`             | `smol` resolves the `memory` model role and its retry chain; `remote` uses the settings below; `none` disables LLM calls.                                                                                                                                                                                     |
| `mnemopi.llmBaseUrl`           | env/default        | OpenAI-compatible LLM endpoint for `llmMode: remote`.                                                                                                                                                                                                                                                         |
| `mnemopi.llmApiKey`            | env/default        | LLM API key for `llmMode: remote`; an environment variable name resolves to its value.                                                                                                                                                                                                                        |
| `mnemopi.llmModel`             | env/default        | LLM model id for `llmMode: remote`.                                                                                                                                                                                                                                                                           |

When the embedding model changes, a bank rebuilds its stored embeddings on open. The bank embeds the whole corpus with the new model first and replaces the stored embeddings only after every batch succeeds, so a missing key, an unreachable endpoint, or a rejected request cannot erase the old ones; the next open tries again. Embedding API requests carry at most `MNEMOPI_EMBEDDING_BATCH_SIZE` texts (default `64`); set it to the provider's limit when that limit is lower, for example `10` for DashScope.

A failed embedding API request (rejected key, unknown model, missing `input_type`, timeout) shows a session warning with the provider's response, once per endpoint, model, and status; print mode writes it to stderr. Recall keeps working on keywords alone until requests succeed.

## Scoping

The coding-agent wrapper applies scoping on top of the underlying `Mnemopi` package:

- `global` uses one shared bank for recall and writes.
- `per-project` writes to and recalls from a bank derived from the current working directory alone — its basename plus a stable hash of its absolute path, independent of the surrounding git layout.
- `per-project-tagged` writes to the project-local bank and recalls from both the project-local bank and the shared global bank, with duplicate recall results merged.

Under `global` and `per-project-tagged`, the `retain` and `learn` tools also accept `scope: "global"`, which writes an item or lesson to the shared bank so every project recalls it. Under `per-project` the option is not offered, because no bank is recalled by every project.

Non-global modes also recall legacy sibling banks whose working-memory rows all carry the current absolute cwd in `metadata.cwd`; mixed-cwd, empty, corrupt, or unreadable banks are excluded. Startup probes at most 64 additional bank directories. New writes still use the current project bank.
The combined project-plus-global behavior lives in the wrapper. The `@oh-my-soup/pi-mnemopi` package itself still exposes banks and constructor options directly, including `bank` for selecting a bank name. Project-local banks other than the shared bank are stored as sibling bank databases managed by Mnemopi's `BankManager`.

## Contradiction-aware recall

In `/settings` → **Memory** → **Mnemopi Contradiction Mode**, choose `active`, `shadow` or `off`. This setting does not select a memory backend. To keep Mnemopi but disable contradiction handling:

```yaml
memory:
   backend: mnemopi
mnemopi:
   contradictionMode: "off"
```

OMS stores each user turn and its replies separately, even when `retainEveryNTurns` batches the writes. Only user text supplies observations. A correction can supersede an earlier turn from the same batch. Existing multi-turn transcripts are checked incrementally for explicit claims, without rewriting the originals or sending them to a model.

Commands such as `Disable caching`, `Correction: Node version is 22` and `Actually make idle 15 minutes instead of 5` work without a model. With an LLM configured, eligible turns can each cost an additional semantic comparison beyond normal fact extraction. For precise claims, use [structured retain](tools/retain.md#revisable-facts).

The configured embedding encoder ranks up to 48 recent observations in the same scope. Local embeddings use [Slang with CPU fallback](#optional-local-gpu-embeddings) in automatic mode. When vectors are unavailable or disabled, word overlap and recency select candidates. The memory model compares up to six candidates and classifies independent facts, confirmations, contradictions and corrections. Property names are open-ended. Similarity alone never authorizes a change.

When a grounded conflicting pair is uncertain, managed mode can ask the configured `slow` role or use more reasoning on the same model. The reviewer must stay on the same provider and endpoint and address the same pair. Both passes share a 15-second judgment deadline. Missing models, ambiguous reviews and ungrounded answers leave the semantic change unapplied. `llmMode: none` disables these model calls; `contradictionMode: off` also disables the structural belief layer. Shadow runs the analysis, including eligible review calls, without changing recall.

Analysis is best-effort and ordered per bank. The queue holds at most 16 inputs including the running comparison. Inputs over 4,096 characters, overflow and shutdown-only retention skip semantic work; the original memory is still retained. Recall does not wait for pending judgments. `/memory enqueue` drains them alongside normal fact extraction.

Claims compete only within the same bank, project, subject, single-valued property and condition. A temporary exception has its own session scope. Even in a shared bank, project observations are distinct from explicit global observations. Different values for open-ended relationships such as `uses` can coexist. An explicit user correction outranks repeated weaker evidence. A new user assignment can change mutable state such as a version; unresolved alternatives are marked `[Disputed]`. Independent confirmation raises confidence, but rereading the same file revision isn't independent evidence.

Active recall checks the sources behind facts and summaries, including cached results. It can substitute the current claim for an old hit, omit stale evidence, or show surviving claims instead of a mixed source. `memory://` still shows the original record. On resume, a delivered recall block remains history; changes to its memories are reported separately. Turning the feature off does not erase the ledger or stored memories.

`/memory stats` reports observation counts per bank, not counts of distinct values. Maximum surprise combines prior confidence, disagreement and source reliability; it is not a probability that the new value is true. Session counters record stale claims, suppressed results and disputed hits. In `shadow` these describe what active mode would do; ordinary results still reach the model.

## Reward learning

In `/settings` → **Memory** → **Reward Learning**, choose `shadow` (default), `auto` or `off`. This learns how often edits pass checks, not whether a fact is true. It changes no permissions and never picks or skips a check. `/memory stats` breaks down observations by check type, shows how many memory links qualify for trials, and reports signed prediction error, proposed and applied swaps, trial results and rollbacks.

After an `edit`, `write` or `ast_edit`, run the usual local checks. Recognized Bash commands, fresh LSP diagnostics (including deferred reports), and [verify](tools/verify.md) can all contribute. A matching check after an observed failure trains the repair estimate. A failed verification baseline is a reproduction, not a penalty. Shared subagent writes and applied isolated patches train delegation estimates only after an independent check in the owner session, never from the child's answer. Tool and strategy estimates are grouped by language and are informational only.

The learner checks file identity and ignores stale, interrupted, replayed, ambiguous or unrecognizable results. Ordinary commands observe a given revision at most once per check type. An incomplete verification plan can supply individual recognized checks without counting as a passing gate. A test suite covering several edits contributes a single observation, not one win per file.

Filtered Bun runs count only executed cases, not the cases filtered out. When a JS/TS test does not directly import an edit, the learner can also follow a workspace package export or one relative import through an unchanged caller. It checks those files again after execution. These indirect links carry weight 0.5 before the multi-file discount and never qualify for recall trials.

Only an intact, project-scoped lesson from `learn` or `retain` delivered before the change can receive memory credit. A newly introduced distinctive code span is direct evidence, including a verbatim call such as `cache.evictExpiredEntries()` in plain prose. Recalling the same lesson again does not erase its original delivery. Otherwise, an already loaded local encoder can compare the added code with the removed code and the delivered lessons. The winning match must be strong, clearly separated from alternatives, and more similar to the new code than the code it replaces. Learning never downloads a model or sends changes to a remote embedding service. Ambiguous matches, belief-bearing rows, global lessons, transcript replays, clipped previews and delegated edits receive no memory credit.

A newly invoked distinctive API can also earn partial credit when its arguments or spacing differ from the lesson (confidence 0.6). A check spanning several edits can credit one unambiguous lesson once, with a further 0.7 multiplier. Neither kind of partial credit qualifies for recall trials.

Pending associations expire after 15 minutes and do not survive session changes. Reward tables keep digests, fixed labels, estimates, weights and counts, not source text, prompts or command output. The most recent 2,048 attempts and 512 estimates are kept per bank and project. Turning learning off ignores previous scores; clearing memory deletes them.

Predictions start at 0.5. Each estimate moves by 20% of the signed prediction error multiplied by evidence weight and attribution confidence. Complete focused verification has weight 1; a single test directly importing one changed file has weight 0.9. Broader tests carry less weight. Typechecks, builds and diagnostics start at 0.4, 0.3 and 0.2 respectively. Multi-file evidence is discounted by the square root of the file count. A semantic memory association multiplies its update by 0.85. Estimates stay within [0, 1] and decay toward 0.5 with a 30-day half-life.

- **Shadow** records proposed swaps without changing recall.
- **Auto** starts in shadow. Only eligible memory-linked tests with combined confidence of at least 0.75 count toward warmup and trials. After at least 12 such outcomes across four sessions in 30 days, new eligible sessions enter a trial: 25% can swap one adjacent pair of lessons within 0.03 retrieval score; the rest keep the original order. This happens after ordinary filtering and cannot restore an excluded memory.
- Only the first qualifying pair-linked result per session contributes to the comparison. A lead of at least 10 percentage points with non-overlapping 95% Wilson intervals and at least 20 outcomes per group raises the share to 75%. Each group uses up to 64 recent outcomes. If the reranked group loses on the latest eight per group, the trial expires after 30 days, or active evidence becomes insufficient, learning returns to shadow and needs fresh evidence.

## Recall previews and full-row reads

Recall results carry clipped content previews, not full rows. Content longer than the preview cap is clipped to the head of the row, or, when another stretch of the row matches more of the query's words, to the window around that stretch; each cut end is marked with `…`. The result also sets `truncated: true` and `full_length` (original character count), so callers can detect clipping without parsing the marker. The cap is `RecallOptions.contentPreviewChars` (default `500`; `0` disables clipping).

For long transcripts OMS chooses a passage matching the query, rather than always returning the beginning. A leading `…` marks a skipped prefix. On resume, changes are checked against the passage originally shown. An independently extracted fact can retain its own text and ID even if the same transcript has other beliefs.

The full row is always reachable by reading `memory://<memory-id>`, which resolves the live working or episodic row and returns its full content behind a small YAML frontmatter header (`id`, `bank`, `store`, `memory_type`, timestamps, `importance`, `veracity`, `session_id`, `metadata`). The coding-agent's model-facing prompts require this read before any `memory_edit update`, since `update` replaces content wholesale and would otherwise discard the unseen tail of a clipped preview.

Retention writes a marker-free transcript projection: when the host supplies an `embedText` override alongside the stored transcript, that projection is used for embedding, working-memory FTS indexing (`COALESCE(embed_text, content)`), and rebuild-reembedding, so retention protocol markers in the stored transcript do not pollute vector and full-text recall.

## Recall ranking weights

OMS reranks a bounded candidate page after checking current beliefs. It favors relevant saved lessons and decisions over conversation, scores the visible excerpts, and can return fewer than `recallLimit` results or none. When a local encoder is already available, it compares the query to up to 16 passages and four alternative windows. This pass doesn't send passages to a remote service or load another model. The `c:` value on a recall result is a ranking score, not the probability that a claim is true.

Run `bun packages/coding-agent/bench/mnemopi-quality.bench.ts` from the repository root for a repeatable offline evaluation. Add `--local` to use cached local embeddings. The benchmark uses a temporary synthetic project and reports visible answer ranks, stale and incorrect results, abstentions, latency and misses. It does not use the current project's memories.

Recall multiplies each memory's score by a weight for its stored `veracity` label and, for episodic memories, by a weight for its degradation tier. Each weight is read from its environment variable on every recall:

| Variable                  | Default | Applies to                                                                                                             |
| ------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------- |
| `MNEMOPI_STATED_WEIGHT`   | `1.0`   | `veracity: stated`, which the coding agent's explicit memory save (the extension `memory.save` API) writes             |
| `MNEMOPI_UNKNOWN_WEIGHT`  | `0.8`   | `veracity: unknown`, which the coding agent's automatic transcript retention writes, and any write that names no label |
| `MNEMOPI_INFERRED_WEIGHT` | `0.7`   | `veracity: inferred`                                                                                                   |
| `MNEMOPI_IMPORTED_WEIGHT` | `0.6`   | `veracity: imported`                                                                                                   |
| `MNEMOPI_TOOL_WEIGHT`     | `0.5`   | `veracity: tool`, which the coding agent's `retain` and `learn` tools write                                            |
| `MNEMOPI_TIER1_WEIGHT`    | `1.0`   | episodic memories at degradation tier 1                                                                                |
| `MNEMOPI_TIER2_WEIGHT`    | `0.85`  | episodic memories at degradation tier 2                                                                                |
| `MNEMOPI_TIER3_WEIGHT`    | `0.7`   | episodic memories at degradation tier 3 or beyond                                                                      |

Sleep consolidation carries a working memory's label onto the episodic memory it produces.

Memories labelled `true` or `likely_true` always weigh `1.0`, and `false` weighs `0`. With `mnemopi.polyphonicRecall`, these weights order the standard ranking that becomes the fused `hybrid` voice; the vector, graph, fact and temporal voices do not apply them.

## LLM and embeddings

FTS and embedding paths use the settings below. `llmMode: smol` resolves the `memory` role and its configured retry chain, fetching credentials at call time. When unset, the role reuses `tiny`, then the fast (`smol`) defaults. It supports both local-inference and online models. `llmMode: remote` uses the OpenAI-compatible endpoint settings; `llmMode: none` disables LLM calls. If no usable model or credential resolves, Mnemopi continues without LLM-backed work. The legacy `providers.memoryModel` setting is migrated into the `memory` role.

FTS-only:

```yaml
memory:
   backend: mnemopi
mnemopi:
   noEmbeddings: true
```

Equivalent constructor shape:

```ts
new Mnemopi({ noEmbeddings: true });
```

Remote embeddings:

```yaml
mnemopi:
   embeddingModel: text-embedding-3-small
   embeddingApiUrl: https://api.openai.com/v1
   embeddingApiKey: ${OPENAI_API_KEY}
```

Equivalent constructor shape:

```ts
new Mnemopi({
	embeddingModel: "text-embedding-3-small",
	embeddingApiUrl: "https://api.openai.com/v1",
	embeddingApiKey,
});
```

Asymmetric embedders embed a search query differently from the text it should find. Instruction-tuned models take a query prefix; NVIDIA NIM retrievers take `input_type`:

```yaml
mnemopi:
   embeddingModel: Qwen/Qwen3-Embedding-8B
   embeddingApiUrl: https://your-endpoint/v1
   embeddingQueryPrefix: "Instruct: Given a question, retrieve stored memories that answer it\nQuery: "
```

```yaml
mnemopi:
   embeddingModel: nvidia/nv-embedqa-e5-v5
   embeddingApiUrl: https://integrate.api.nvidia.com/v1
   embeddingInputType: true
```

`embeddingQueryPrefix` only changes recall queries. Toggling `embeddingInputType` does not re-embed stored memories; a NIM retriever that requires it never stored vectors without it.

Remote LLM:

```yaml
mnemopi:
   llmMode: remote
   llmBaseUrl: https://api.openai.com/v1
   llmApiKey: ${OPENAI_API_KEY}
   llmModel: gpt-4.1-mini
```

Equivalent constructor shapes:

```ts
new Mnemopi({ llm: { baseUrl, apiKey, model } });
new Mnemopi({ llmBaseUrl: baseUrl, llmApiKey: apiKey, llmModel: model });
```

Dynamic function LLM for rotating OAuth tokens:

```ts
new Mnemopi({
	llm: async (prompt, opts) => {
		const token = await getFreshOauthToken();
		return await completeWithPiAi(prompt, {
			token,
			maxTokens: opts?.maxTokens,
			temperature: opts?.temperature,
		});
	},
});
```

Managed memory-role LLM:

```yaml
mnemopi:
   llmMode: smol
```

The coding agent resolves the `memory` role and passes a dynamic completion function so every Mnemopi LLM call can fetch current provider credentials at call time and try the role's fallback candidates:

```ts
new Mnemopi({
	llm: async (prompt, opts) => completeMemoryRoleWithCurrentAuth(prompt, opts),
});
```

### Optional local GPU embeddings

OMS runs local BERT-family embeddings on a [Slang](https://shader-slang.org/) GPU backend or its native CPU encoder. Both read named FP16 or FP32 weights directly from ONNX files and reuse the existing FastEmbed model IDs and cache layout (`~/.oms/cache/fastembed/`). Missing weights and tokenizer files download on demand. Switching devices does not change the model, remote embeddings or the `memory` LLM.

For GPU inference, set `SLANG_DIR` to the Slang SDK root or put `slangc` on `PATH`. The parent OMS process resolves the compiler library under `bin` on Windows or `lib`/`lib64` elsewhere and passes its absolute path to the embedding worker thread. The worker loads the library directly; it does not run `slangc` or need its own SDK search path. The shader source ships with OMS, including AOT builds.

With `MNEMOPI_EMBEDDING_BACKEND` unset or `auto`, OMS goes straight to CPU if it cannot find the compiler library. Otherwise, on Windows and Linux it tries CUDA when it finds `nvcc` on `PATH` or NVRTC under `CUDA_PATH`, `CUDA_HOME` or `/usr/local/cuda`, then Vulkan, then Direct3D 12 (Windows x64). WebGPU is the last GPU option on these systems and the only one on other platforms. GPU execution requires half-precision support. WebGPU uses the host's implementation or installs Dawn on demand. If no GPU backend works, OMS falls back to the native CPU encoder.

Set `MNEMOPI_EMBEDDING_BACKEND=slang` to require GPU inference or `cpu` to skip GPU setup. Only the OMS host accepts `dx12` to require native Direct3D 12.

The [standalone Mnemopi package](../packages/mnemopi/README.md#configuration) uses the same Slang SDK discovery but runs in-process and supports only Vulkan for GPU inference. In `auto` mode it falls back to CPU if the compiler or device is unavailable or GPU execution fails. Its default model is `BAAI/bge-small-en-v1.5` (384 dimensions); OMS defaults to `BAAI/bge-base-en-v1.5` (768 dimensions).

Direct3D 12 compiles the Slang kernels to DXIL and dispatches them directly, without WebGPU. It requires Shader Model 6.2 with native 16-bit operations. Install the Windows SDK or put a matching `dxcompiler.dll` and `dxil.dll` beside the Slang compiler or `dxc.exe` on `PATH`.

CUDA reuses compiled PTX across launches and models at `~/.oms/cache/fastembed-runtime/slang-encoder.ptx`. A shader change, Slang library path or file metadata change, or different `CUDA_PATH`/`CUDA_HOME` invalidates the entry. Corrupt entries are rebuilt; a read-only cache does not prevent compilation. Device setup and weight uploads still happen when a worker loads a model.

## Operational notes

- The default shared database lives under the agent memories directory in `mnemopi/mnemopi.db`; project-scoped banks use sibling database paths under that Mnemopi directory.
- `/memory clear` removes every scoped Mnemopi SQLite database and sidecar WAL/SHM files for the active configuration.
- `/memory enqueue` forces retention of the current session, flushes pending fact extractions, and runs Mnemopi sleep/consolidation for eligible working-memory rows.
- `/memory stats` and `/memory diagnose` render backend-specific bank statistics/diagnostics when the Mnemopi backend is active.
- Subagents do not own separate Mnemopi retain loops; they alias the parent state when a parent Mnemopi state exists, and otherwise remain inert.
- At primary backend startup, eligible working-memory rows are promoted across owned banks before the first write can TTL-trim them. Promotion failures are logged without disabling the backend.
- Backend startup is best-effort. If database/model initialization fails, the session continues with Mnemopi inert and logs a warning; memory tools then report that the backend is not initialized.
- Sessions in the same OMS process share a local encoder per model, cache directory and backend selection. Separate OMS processes load separate models. Slang runs on a dedicated thread; the native CPU encoder runs in a child process to keep inference off the agent's event loop. Workers are released after `gpu.idleMinutes` (default 15) without work. A steady-state request that exceeds two minutes fails and the next request starts a fresh worker.

## Shutdown and durability

Normal interactive and print-mode exit uses a deliberately lighter path than `/memory enqueue`:

1. The primary state retains the current transcript with new fact extraction disabled.
2. It flushes extractions that were already in flight, but does not run per-session sleep or full cross-session promotion.
3. Once the drain settles, it closes the owned SQLite bank handles. The process-owning session releases the model workers after disposal, since consolidation may still need them.

Aliased subagent states do not own or close the shared banks; the parent state owns final retention, flushing, and handle closure.

Interactive and print exits give this drain 1.5 seconds. If the budget expires, shutdown detaches the in-flight drain and arranges for handles to close when it settles rather than racing writes against closed databases. The process may exit first. Working-memory rows already written remain durable, but promotion or embedding for the last few turns can remain incomplete; earlier turn retention performed at agent end is unaffected.

`/memory enqueue` is the explicit stronger durability boundary: it forces retention, flushes pending extraction, and runs full sleep/consolidation across the owned banks. It does not bypass Mnemopi's age gate: `sleepAllSessions` selects unconsolidated working-memory rows older than `Math.floor(workingMemoryTtlHours / 2)` hours (12 hours with the default 24-hour TTL). Fresh rows therefore remain in working memory after an immediate enqueue. Use the command before exit to force retention and flush pending work, or after the age gate to promote eligible rows; normal shutdown does not promote them.
