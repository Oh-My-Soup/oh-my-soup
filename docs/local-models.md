# Local Model Catalog and Experiments

This document covers the on-device models in the `local` catalog and records the tiny-model experiments behind the shipped title and memory recommendations. Model selection is role-based: use `modelRoles.<role>` for the primary selector and `retry.fallbackChains.<role>` for ordered alternatives. Catalog entries are authored in `packages/catalog/src/compat/rules/providers/local.kdl`; text model exports live in `packages/coding-agent/src/tiny/models.ts`. Benchmark timings below are historical measurements, not current-runtime guarantees.

```yaml
modelRoles:
   tiny: local/lfm2.5-230m
   memory: local/lfm2-1.2b
   speech: local/kokoro
   dictation: local/parakeet-tdt-0.6b-v3
   # A local tiny model may also serve typed judgments:
   judge: local/lfm2-1.2b

retry:
   fallbackChains:
      tiny: []
      memory: []
      speech: []
      dictation: []
      judge: []
```

An explicit empty chain keeps each workload local. Leaving a model-kind chain unset instead uses that role's built-in priority list. The `default` fallback chain does not apply to `speech`, `dictation`, or `judge`.

Inspect the catalog with `oms models --kind tiny`, `oms models --kind tts`, and `oms models --kind stt`. Download tiny models with `oms tiny-models list`, `oms tiny-models download <model-id>`, or `oms tiny-models download all`. Run `oms setup speech` to choose, persist, and download the local speech and dictation models selected by their roles.

The tiny-model CLI and source registry retain **title** and **memory** groupings because those are the workloads used to benchmark and recommend model sizes. They are not runtime model classes: every entry in both groups has catalog kind `tiny`, and any compatible entry can be assigned to `tiny`, `memory`, or `judge`. Choose based on quality and resource needs rather than the CLI grouping alone.

## Native inference and downloads

OMS runs its own inference kernels in workers. No ONNX Runtime installation is needed. Local means the inputs are processed on-device, not that the installer includes the models. On first use or prefetch, OMS downloads the selected Hugging Face assets to `~/.oms/agent/cache/tiny-models/<owner>/<repo>/` by default. Prefetch before going offline.

Native text models require `model.safetensors` (or its index and **all** shards), model and generation configs, tokenizer files and the chat template. A cached quantized graph from a previous release does not replace these files. The table gives approximate decimal download sizes including tokenizer and configuration files, **not** peak RAM or VRAM. `oms tiny-models download all` includes Qwen3 and both multi-shard models.

| Role selector | Native checkpoint repository | Download |
| --- | --- | ---: |
| `local/lfm2.5-230m` | `LiquidAI/LFM2.5-230M` | 464 MB |
| `local/lfm2.5-350m` | `LiquidAI/LFM2.5-350M` | 714 MB |
| `local/falcon-h1-90m` | `tiiuae/Falcon-H1-Tiny-90M-Instruct` | 185 MB |
| `local/qwen3-1.7b` | `Qwen/Qwen3-1.7B` | 4.07 GB |
| `local/llama3.2:3b` | `unsloth/Llama-3.2-3B-Instruct` | 6.44 GB |
| `local/gemma-3-1b` | `unsloth/gemma-3-1b-it` | 2.03 GB |
| `local/qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` | 3.09 GB |
| `local/lfm2-1.2b` | `LiquidAI/LFM2-1.2B` | 2.35 GB |

### Device and precision

Set `providers.tinyModelDevice` persistently or `PI_TINY_DEVICE` for one run. The setting's `default` leaves the override unset.

- `auto` (built-in): try Slang/Vulkan, then use CPU if initialization fails.
- `vulkan`: require GPU acceleration. Install a Vulkan driver and make the Slang compiler library discoverable by setting `SLANG_DIR` to the SDK root or putting `slangc` on `PATH`. On Linux, `OMS_NATIVE_LIBRARY_PATH` appends colon-separated library directories to `LD_LIBRARY_PATH` for inference workers only.
- `cpu`: use the OMS CPU kernels without the Slang SDK.
- `mlx`: opt into a separate Apple silicon **text** worker, described below. Speech still uses the native engines.

Vulkan accelerates matrix projections; it does not move the entire application or decoder to the GPU. The CPU still handles tokenization, generation control and token selection. Device fallback does not change the model or route inputs to a cloud provider.

`providers.tinyModelDtype` (`PI_TINY_DTYPE` per run) controls how native text, Whisper and Kokoro linear weights are represented **after loading**. It does not select a smaller download. Allow memory for checkpoint loading, intermediate tensors and caches as well as packed weights. The setting's `default` uses each model's precision: `q4` for text, and the defaults [below](#local-speech-and-dictation-models) for speech. Explicit `auto` instead selects `fp16`. Other choices are `fp32`, `fp16`, `q8`, `int8`, `uint8`, `q4`, `bnb4`, `q4f16`, `q2`, `q2f16`, `q1`, `q1f16`.

### GPU residency

The interactive CLI warms [numeric compute](tools/gpu.md) and eligible native diff
pipelines after its first frame. That step neither downloads nor loads model weights.
Text inference, embeddings, speech and prediction workers keep their own runtime
state. `gpu.idleMinutes` (default 15) controls how long idle workers stay resident.
Active requests and live speech streams prevent eviction. The next call may pay model
loading costs again. Disconnecting or shutting down can release resources earlier.

### Text worker lifetime

- **One text worker per model/backend, keep-alive not persistent**: each tiny text model/backend
  pair is served by one machine-wide worker owning
  `~/.oms/run/tiny/<model>-<backend>.sock` (Windows: a named pipe).
  Native and MLX workers for the same model can coexist. The first oms process that needs
  the pair spawns it detached (log next to the socket, `<model>-<backend>.log`);
  other oms processes connect, so weights are not duplicated per oms instance.
  The worker exits after the configured idle window (`OMS_TINY_WORKER_IDLE_MS` overrides
  the window for tests). With no connected clients, it finishes any in-flight work and
  allows five seconds for reconnection before exiting (MLX checks every five seconds).
  The next request starts a fresh worker. A per-worker OS lock serializes startup through
  the first successful ping: a Windows named mutex, a Linux abstract Unix socket, or
  `flock` on other Unix systems. The OS releases the lock if the starter dies.
  `ping` returns a launch tag (`<oms version>|native|<device>|<dtype>` with empty fields for unset overrides, or
  `mlx|<mlx-lm version>|<script crc>`), so an oms upgrade or a changed
  `providers.tinyModelDevice`/`providers.tinyModelDtype` replaces a stale native worker;
  MLX replacement follows its runtime version/script tag. Concurrent native clients with
  conflicting device/dtype settings can replace each other's worker, so agree on those settings.
  The protocol is message-level (`load`, `chat` with messages / prefill /
  stop / max tokens); prompt construction and title extraction live in the client so both worker
  kinds are interchangeable.
- **MLX (Apple silicon only)**: `PI_TINY_DEVICE=mlx` selects `mlx-server.py` running from a pinned `mlx-lm` venv
  that oms installs under `~/.oms/agent/cache/tiny-mlx-runtime/` on first use (via `uv`, else
  `python3 -m venv` with Python ≥ 3.10). It downloads the model's pre-quantized 4-bit MLX export
  (`mlxRepo` in the registry) into `~/.oms/agent/cache/tiny-models/mlx/` with per-byte progress
  (both directories sit under `$XDG_CACHE_HOME/oms/cache/` instead when XDG caching is enabled),
  loads it with `mlx_lm.load`, and serves the same message protocol. MLX ignores `PI_TINY_DTYPE`.
  On an unsupported host or if MLX worker startup fails, OMS uses native CPU inference, which
  requires the native checkpoint even if the MLX export is already cached.

## Historical measurements

The load times, title benchmark and memory experiments below used earlier exports and execution paths. They explain the model recommendations, **not** current cache sizes, native latency or device defaults.

On an M4 Max, the optional MLX worker took 15.7 s for cold environment setup, LFM2.5-230M download and load. Warm titles took 15–60 ms. The 984 MB Qwen3-1.7B MLX export answered a memory extraction in about 200 ms.

In the earlier q4 CPU runs, parallel multi-GB downloads saturated I/O and made loads appear to take minutes. Isolated warm loads were much shorter:

   - TinyLlama-1.1B q4: ~0.5s
   - Llama-3.2-1B q4: ~2.8s with graph optimization / ~0.5s without
   - LFM2-1.2B q4: ~0.36s
   - Qwen2.5-1.5B q4: ~1.5s
   - Qwen3-1.7B q4: ~1.6s
   - gemma-3-1b q4: ~1.1s

## Task 1: Session title generation (`modelRoles.tiny`)

**Task**: turn the first user message into a 3–7 word title. Tiny models (sub-1B) suffice.

**Winning recipe**:

- Plain system prompt (no few-shot).
- **Prefill** the assistant turn with `<title>` and **stop at `</title>`**, then take the first line.
- Greedy decoding (`do_sample:false`), `enable_thinking:false` in the chat template.

**What we learned**:

- **Few-shot examples contaminate sub-0.6B titles** with copied example subjects. The current
  local title system prompt contains no examples.
- **Casing instructions become output** on the smallest models. [`normalizeGeneratedTitle`](../packages/coding-agent/src/tiny/text.ts)
  reconciles casing after generation, so the prompt omits that rule.
- **Token biasing (`bad_words_ids`) is a confirmed no-op** here — the prefill already controls the
  opener.

**Historical title benchmark** (30 recent first-session prompts, previous q4 CPU exports, no examples; cache column refers to those exports):

| Model              | Cache | Warm mean / p95 | 3–7 words | Observed tradeoff                               |
| ------------------ | ----: | --------------: | --------: | ----------------------------------------------- |
| LFM2.5-230M        | 214MB |      93 / 194ms |     21/28 | Best semantic balance; occasional generic title |
| Falcon-H1-Tiny-90M | 147MB |     117 / 174ms |     17/29 | Smallest; lower fidelity on complex inputs      |
| LFM2.5-350M        | 292MB |     166 / 266ms |      4/30 | Aggressively terse, often a one-word label      |

**Shipped local options**: `lfm2.5-230m`, `lfm2.5-350m`, `falcon-h1-90m`.
When `modelRoles.tiny` is unset, title generation resolves its built-in online role path; no local weights are downloaded automatically. A local primary is an explicit no-billing boundary: if its worker fails or returns no title, the session stays untitled instead of falling through to an online model. `display.stepSummaries` captions follow the same rule: a failing local primary leaves the step uncaptioned and sends no step text online. The default download for a bare `oms tiny-models` command is `lfm2.5-230m`.

## Task 2: Mnemopi memory (`modelRoles.memory`)

Mnemopi runs two small-LLM tasks:

1. **Extraction** — pull durable, structured items from a single message.
2. **Consolidation** — summarize a list of memories into 1–3 faithful sentences.

The historical comparison focused on models larger than the title candidates: LFM2-1.2B, Qwen2.5-1.5B, Qwen3-1.7B and Gemma-3-1B (q4, CPU), with four parallel agents each running 27–31 experiments.

### Extraction findings

The experiments exposed two problems with the stock 5-category JSON prompt:

1. The all-empty example `{"facts":[],...}` was **copied verbatim**, producing no facts.
2. Object-valued category entries previously became `[object Object]`.

The managed memory path now puts extraction instructions in a system turn and the raw
message in the user turn, for both local and online models. It requests **one plain-text
fact per line**, or exactly `NO_FACTS` for greetings and other nonpersistent content.
The current parser also accepts structured category objects with string entries or
recognized text fields; it no longer coerces arbitrary objects to strings.

### Technique polarity flips vs titles

- At 1B+, **few-shot is the dominant quality lever**: e.g. Qwen2.5-1.5B extraction F1 0.52 → 0.83
  going 1 → 3 shots; gemma recall 0.65 → 0.92 with 2 shots.
- **Prefill HURTS extraction** — it forces output on small talk, producing false positives.
- **System-split** (instructions in the system role) helps models that have a system role.
- **Greedy >= temperature** for both tasks.
- **Token biasing** is again a no-op.

### Per-model verdicts (head-to-head, 16-fixture set)

- **Qwen3-1.7B** — most disciplined extraction: returns empty on small talk, no buried-fact leak,
  preserves language, clean flat JSON. Weaknesses: coarse granularity, missed a multi-turn value
  update.
- **Qwen2.5-1.5B** — best extraction granularity (atomic facts), caught the value update, zero
  small-talk leakage. Weaknesses: weakest consolidation (run-on, no dedup) and one degenerate
  buried-fact output.
- **gemma-3-1b** — best consolidation (dedup works, faithful, clean single-memory). Weaknesses: leaks
  small talk and translated German.
- **LFM2-1.2B** — solid and fastest to load. Weaknesses: `Label: value` noise, small-talk + buried
  leaks, a fluffy single-memory summary.

### Recommendation and current availability

The experiments favored **`local/qwen3-1.7b`** for extraction precision. It runs on native CPU or Vulkan as well as optional MLX. OMS disables thinking in the chat template. `local/lfm2-1.2b` is an all-rounder, `local/gemma-3-1b` favors consolidation, and `local/qwen2.5-1.5b` favors fine-grained extraction. `local/llama3.2:3b` is a larger alternative outside that comparison.

An unset `modelRoles.memory` follows the effective `tiny` role and then the built-in smol priority list. Choosing a local `tiny` model can therefore make memory local too. Set `modelRoles.memory` explicitly to use a different model for memory.

### Memory embeddings

`modelRoles.memory` selects the language model, not the embedding encoder. Local embeddings default to `BAAI/bge-small-en-v1.5`. `MNEMOPI_EMBEDDING_BACKEND=auto` tries Slang GPU kernels and falls back to native CPU; use `slang`, `dx12` (Windows), or `cpu` to require a backend. GPU and CPU read the same cached model data under `~/.oms/cache/fastembed/` by default. The `.onnx` file stores weights; OMS reads them directly.

### Mnemopi parser behavior

`packages/mnemopi/src/core/extraction.ts` preserves structured facts, instructions,
preferences, timelines, and knowledge-graph triples. It extracts recognized text fields
from object-valued entries rather than returning `[object Object]`. The plain-line
fallback still ignores lines of 10 characters or fewer, so a short fact such as
`Name: Can` is discarded; structured string entries do not have that length gate.

## Local speech and dictation models

The `speech` role accepts TTS catalog models and the `dictation` role accepts STT catalog models. `oms setup speech` offers the local entries accepted by those roles, persists the selected `modelRoles.speech` and `modelRoles.dictation` values, and downloads their model/runtime files.

### Text to speech

`local/kokoro` synthesizes 24 kHz mono audio. The worker downloads about **333 MB** from `mlx-community/Kokoro-82M-bf16`: `config.json`, the 327 MB **F32** `kokoro-v1_0.safetensors` checkpoint and 12 `voices/<id>.safetensors` files. Despite the repository name, this does not require MLX. The default projection precision is `q8`. First use also installs `phonemizer@1.2.1` for text processing under `~/.oms/agent/cache/tts-runtime/phonemizer-1.2.1/`. Kokoro follows the native device setting, treating `mlx` as `auto`.

Kokoro voice selection remains independent of the model role. Set `tts.localVoice` for the `tts` tool and `speech.voice` for assistant-output vocalization. Available local voice ids are `af_heart` (default), `af_bella`, `af_nicole`, `af_aoede`, `af_kore`, `af_sarah`, `am_michael`, `am_fenrir`, `am_puck`, `bf_emma`, `bm_george`, and `bm_fable`. Changing voices does not download another model. Speaking rate is likewise split: `tts.localSpeed` for the `tts` tool and `oms say`, `speech.speed` for vocalization (both default `1`, clamped to `0.5`–`2.5`).

`local/phonon-31m` is an extra English-only TTS model: Phonon 31M (`gradium/phonon-31m-en`, pinned revision; about 68 MB plus 12 voice embeddings from `gradium/phonon-voices`) runs through the native `PhononTts` binding in oms-natives, so it needs no second runtime. Select it with `modelRoles.speech: local/phonon-31m`; its voices are `harper`, `hadley`, `delia`, `everly`, `easton`, `preston`, `miles`, `trevor`, `maeve`, `bryony`, `edwin`, and `hugh`.

### Speech to text

Use the following catalog selectors. Sizes are approximate decimal downloads, including configuration and tokenizer or token files.

| Selector | Repository | Stored weights | Default projections | Download |
| --- | --- | --- | --- | ---: |
| `local/whisper-base` | `openai/whisper-base` | F32 safetensors | q8 | 293 MB |
| `local/whisper-small` | `openai/whisper-small` | F32 safetensors | q8 | 970 MB |
| `local/whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | F16 safetensors | q4 | 1.62 GB |
| `local/parakeet-tdt-0.6b-v3` | `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | int8 ONNX files | fixed | 672 MB |
| `local/nemotron-streaming-en-0.6b` | `csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25` | int8 ONNX files | fixed | 662 MB |

Whisper requires `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json` and `tokenizer_config.json`. Parakeet and Nemotron instead reuse `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` and `tokens.txt`. The ONNX files supply weights to OMS kernels on both devices; no external recognizer runs, and `PI_TINY_DTYPE` does not change these models.

`PI_STT_DEVICE` controls **all** local recognizers, not synthesis:

- Unset: inherit an explicit `cpu` or `vulkan` tiny device; otherwise use automatic selection.
- `auto`: honor a tiny `cpu` preference, otherwise try Vulkan on Windows and Linux and fall back to CPU. Other platforms use CPU. Unlike leaving the variable unset, this does not inherit a requirement for Vulkan.
- `cpu` or `vulkan`: override the tiny device and require that backend. Missing Slang or failed Vulkan initialization is an error in `vulkan` mode.

The transducer Vulkan path runs subsampling, the FastConformer encoder, LSTM decoder and joiner on the GPU with quantized weights and f32 activations. CPU code handles audio processing and greedy decoding decisions. CPU mode runs the neural stages on CPU too. Parakeet processes windows of up to 30 seconds. CPU and GPU transcripts can differ by individual tokens.

Choose Nemotron for live English dictation. It processes new audio in 160 ms chunks and updates the draft while recording, without repeatedly decoding the whole phrase. The chunk size is not a guarantee of word-display latency. The first recording waits for the recognizer to load; later recordings reuse it. Audio stays on your machine. The multilingual default remains Parakeet.

In Tern, click the microphone beside Send, speak when **Recording · Stop** appears, then click Stop to finish the draft. This button never submits automatically. Keyboard dictation still follows `stt.submitTrigger`.

## Word prediction

Set `spelling.autocomplete: smollm` to opt into [SmolLM2 word prediction](../packages/natives/README.md#word-prediction). The `auto` autocomplete setting keeps the n-gram predictor. SmolLM2 selects its device independently of speech and tiny models. By default it tries Vulkan on Windows and Linux or Metal on macOS, then uses CPU if unavailable. Its Vulkan shaders are embedded, so it needs no Slang SDK at runtime. Set `PI_SMOLLM_DEVICE` to `cpu`, `vulkan`, or `metal` to require that backend.

## Integration notes

- Local tiny inference for title, memory, or judgment workloads is selected with a `local/<model-id>` role assignment. An unset `tiny` role stays on its online default; an unset `memory` role follows the effective `tiny` role and can therefore become local when `tiny` is local. Unset `speech` and `dictation` roles use their own built-in priority lists, whose first candidates are local.
- Local inference runs **in a worker** (off the main thread); weights are downloaded only when a local candidate is used or explicitly prefetched with `oms tiny-models` or `oms setup speech`, then cached on disk.
- Session-title generation uses `modelRoles.tiny`; Mnemopi extraction and consolidation use `modelRoles.memory` when its LLM mode is enabled. Their distinct prompts and benchmark groups do not impose separate runtime model types.
- Auto-thinking, Smart unexpected-stop detection, typed Eval judgments, and AI-assisted git staging use the `judge` role. Assign `typesafe/jev-1.14.0` for TypeSafe or a compatible local tiny model for on-device judgment; order alternatives under `retry.fallbackChains.judge`.
- Managed memory extraction uses the shared line-format, small-talk-guarded system prompt on both local and online transports. A local primary additionally selects the local consolidation prompt. Explicit external Mnemopi endpoints remain authoritative instead of being replaced by the memory role.
