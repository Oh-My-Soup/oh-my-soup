# tts

> Generate a speech audio file from text using the speech model role and write it to `output_path`.

## Source

- Entry: `packages/coding-agent/src/tools/tts.ts`
- Model-facing prompt: `packages/coding-agent/src/prompts/tools/tts.md`
- Speech role selection: `packages/coding-agent/src/config/model-resolver.ts`, role default chains in `packages/catalog/src/compat/rules/runtime/behavior.kdl` (`roleDefaultModels()`)
- Cloud transports: `packages/ai/src/speech/`
- Local voice catalog: `packages/coding-agent/src/tts/models.ts`
- Local worker client: `packages/coding-agent/src/tts/tts-client.ts`
- Session injection: `packages/coding-agent/src/sdk.ts` (`speechgen.enabled`)

The SDK registers this write-approved custom tool when `speechgen.enabled=true` (default `false`), unless tool registration is restricted or a same-named tool is already registered. Live setting changes add or remove the SDK-owned entry. The tool has `strict=false`.

## Inputs

| Field         | Type             | Required | Description                                                                                                                                          |
| ------------- | ---------------- | -------: | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `text`        | `string`         |      Yes | Text to synthesize. Must be `1..15000` JavaScript string characters.                                                                                 |
| `voice_id`    | `string`         |       No | Cloud voice id. Omitted: the model's configured `voice`, else xAI's `eve`; OpenAI-compatible speech without either sends no voice. Local synthesis uses `tts.localVoice` instead. |
| `language`    | `string`         |       No | Speech language for xAI; omitted sends `auto` (auto-detect). Ignored by local and OpenAI-compatible speech.                                         |
| `output_path` | `string`         |      Yes | Destination resolved relative to session cwd. Case-insensitive `.wav` requests WAV; any other suffix requests MP3.                                   |
| `sample_rate` | `number.integer` |       No | xAI sample-rate override. Ignored by local and OpenAI-compatible speech.                                                                             |
| `bit_rate`    | `number.integer` |       No | xAI MP3 bit-rate override. Ignored for WAV and by local and OpenAI-compatible speech.                                                                |

## Outputs

- Success returns one text block and `details = { bytes, voiceId, codec, backend }`.
   - Cloud: `Saved <bytes> bytes to <path> (model=<provider>/<model>, voice=<voice>, codec=<codec>).`
   - Local: names the actual WAV path, `<model>/<voice>`, sample rate, and any container substitution.
   - `backend` is `"local-inference"`, `"xai-tts"`, `"openai-speech"`, or `"xiaomi-tts"`.
- No matching speech model, exhaustion of missing-key/HTTP failures, or a `null` local-worker response returns `isError: true` with one text block and no `details`.
- Other exceptions, caller cancellation, and transport timeouts propagate.

## Flow

1. Resolve cwd, destination, and requested codec.
2. Build the available `tts`-kind model pool and resolve `modelRoles.speech` plus `retry.fallbackChains.speech`. When no explicit configuration is present, the priority list is `local/kokoro`, `xai/grok-tts`, `xai-oauth/grok-tts`.
3. For MP3, reorder only non-explicit candidates so cloud models precede local models. Explicit primary/fallback slots retain their positions. WAV preserves the resolved chain order.
4. Try candidates sequentially:
   - `local-inference` calls the local worker with the selected model id, `tts.localVoice`, and `tts.localSpeed`, encodes PCM16 WAV, and writes it. Per-call voice, language, sample rate, and bit rate are ignored.
   - `xai-tts` calls the selected model's `<baseUrl>/tts` through the model-registry credential resolver. It sends text, voice, and `language` (`auto` when the caller gives none), and an explicit `output_format` only when WAV or non-default sample/MP3 bit rates require it.
   - `openai-speech` calls the selected model's `<baseUrl>/audio/speech` with `{ model, input, response_format, voice? }`; voice is `voice_id`, else the model's configured `voice`, else omitted. This includes compatible providers such as DeepInfra, not just OpenAI.
   - `xiaomi-tts` posts Xiaomi MiMo's TTS request to `<baseUrl>/chat/completions`: the text as an `assistant` message, `instructions` as a leading `user` message when given, and `{ format, voice? }` under `audio`; the reply carries base64 audio at `choices[0].message.audio.data`.
   - A cloud model whose `speechFormats` lacks the requested codec is asked for the other one (MP3 ↔ WAV) and the result goes to the sibling path with that extension; a model that returns neither is recorded as a failure and skipped.
5. Missing API keys and provider HTTP errors advance to the next candidate. A local `null` response returns its error immediately; other failures do not trigger fallback.

## Modes / Variants

- Local: `local/kokoro` runs Kokoro-82M in an OMS worker and produces 24 kHz mono PCM16 WAV.
- Local (extra): `local/phonon-31m` runs Phonon 31M (`gradium/phonon-31m-en`, pinned revision) through the native `PhononTts` binding in oms-natives; English only, 24 kHz PCM16 WAV. Select it with `modelRoles.speech: local/phonon-31m`; its weights (~68 MB plus 12 voice embeddings) download on first use.
- xAI: Grok Voice cloud synthesis; MP3 or WAV.
- OpenAI-compatible speech: selected cloud model and endpoint; MP3 or WAV.
- Xiaomi (`xiaomi-tts`): MiMo TTS preset voices; MP3 or WAV.

## Local setup

Set `modelRoles.speech: local/kokoro` and `retry.fallbackChains.speech: []` to keep synthesis local even for MP3 requests. Use `oms setup speech` to prefetch the local speech and dictation assets before going offline.

First use downloads about **333 MB** to `~/.oms/agent/cache/tiny-models/mlx-community/Kokoro-82M-bf16/` by default: `config.json`, the 327 MB F32 `kokoro-v1_0.safetensors` checkpoint and all 12 `voices/<id>.safetensors` files. Switching among these voices needs no further download. OMS also installs `phonemizer@1.2.1` on demand under `~/.oms/agent/cache/tts-runtime/phonemizer-1.2.1/` for text processing.

`providers.tinyModelDevice` (`PI_TINY_DEVICE` per run) defaults to trying Slang/Vulkan for matrix projections, then using CPU if initialization fails. Set `vulkan` to require acceleration or `cpu` to disable it. Despite the checkpoint repository name, Kokoro does not use MLX; `mlx` behaves like `auto` for synthesis. `PI_STT_DEVICE` affects dictation only.

`providers.tinyModelDtype` (`PI_TINY_DTYPE` per run) changes projection precision after loading, not the downloaded checkpoint or WAV format. Kokoro defaults to `q8` projections. See [device and precision](../local-models.md#device-and-precision) for available settings and GPU prerequisites.

## Side Effects

- Network: cloud synthesis calls the selected endpoint; local setup downloads missing model and voice files and installs the phonemizer (Kokoro only).
- Filesystem: writes the destination, or a sibling `.wav` when the chain reaches local (or a WAV-only cloud model) for a non-WAV destination, or a sibling `.mp3` when an MP3-only cloud model serves a `.wav` destination.
- Session state: reads cwd, model registry, session id, speech-role settings, `tts.localVoice`, and `tts.localSpeed`.
- Cancellation: cloud requests combine the caller signal with a 60-second timeout; local synthesis receives the caller signal.
- Streaming: single-shot; no `onUpdate` progress.

## Limits & Caps

- Text limit: `1..15_000` JavaScript string characters for every backend.
- xAI defaults: voice `eve`, sample rate `24000`, MP3 bit rate `128000`.
- Built-in xAI voices: `ara`, `eve`, `leo`, `rex`, `sal`; custom voice ids are accepted.
- Local rate: `tts.localSpeed` defaults to `1`, clamped to `0.5`–`2.5`. Assistant vocalization uses separate `speech.voice` and `speech.speed` settings.
- Phonon voices: `harper`, `hadley`, `delia`, `everly`, `easton`, `preston`, `miles`, `trevor`, `maeve`, `bryony`, `edwin`, and `hugh`. Phonon's speaking rate is calibrated for `0.8`–`1.3`.
- Default local voice: `af_heart`; the settings catalog also includes `af_bella`, `af_nicole`, `af_aoede`, `af_kore`, `af_sarah`, `am_michael`, `am_fenrir`, `am_puck`, `bf_emma`, `bm_george`, and `bm_fable`.

## Errors

- Empty candidate chain: `No available speech model matches the speech role.`
- All retryable candidates failed: `Speech synthesis failed for every candidate: <provider/model>: <error>; ...`.
- Cloud HTTP errors include status and at most the first 300 characters of provider detail.
- A local worker `null` response reports the model id and possible worker/model-download issue.
- Caller cancellation, the cloud timeout, filesystem write errors, unsupported speech APIs, and thrown local-worker failures propagate rather than becoming fallback results.

## Notes

- No local MP3 encoder is bundled. A local request for `speech.mp3` writes `speech.wav` and reports the substitution.
- There is no per-call model selector. Configure the speech role and fallback chain; local voice selection remains a setting.
- `speech.enabled` (vocalizer) stays on local synthesis unless `speech.cloud` is on. With it on, an explicitly configured cloud model first in the role chain speaks each segment as WAV (models whose `speechFormats` lack `wav` are skipped). A failing model is dropped for the rest of the utterance; one that fails with a missing key, a 4xx other than 408/425/429, or audio that is not decodable WAV is skipped for five minutes. Cloud segments use the model's configured `voice` and the provider's default rate; `speech.voice` and `speech.speed` apply to local synthesis only. Audio from a fallback model with another sample rate is resampled to the utterance's first rate, and a warning is logged when every model in the chain failed.
