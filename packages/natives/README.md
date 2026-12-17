# @oh-my-soup/pi-natives

Native Rust functionality via N-API.

## What's Inside

- **Grep**: Regex-based search powered by ripgrep's engine with native file walking and matching
- **Find**: Native glob-based file/directory discovery with gitignore support
- **SIXEL**: Terminal image encoding for SIXEL-capable terminals (decode, resize, encode in one pass)
- **Audio**: Cross-platform low-latency microphone capture and gapless speaker playback
- **WebRTC**: Native Opus media, SDP offer/answer negotiation, and data-channel events for live sessions
- **File locking**: Process-owned cross-process locks with in-memory kernel names on Windows, open-file-description lock sidecars on Linux and `flock(2)` sidecars on other Unix platforms
- **Local IPC**: `IpcServer`/`IpcConnection` over Unix sockets and Windows named pipes — owner-only access, single-instance binding with stale-endpoint takeover, newline or raw framing; `ipcEndpoint(dir, name)` names endpoints per platform
- **PDF**: In-memory PDF-to-Markdown extraction with OCR-page classification via `pdf-inspector`
- **Binary patches**: `applyBinaryPatch(oldPath, patchPath, outPath, expectedSize)` applies an HDiffPatch single-stream patch (HDIFFSF20, zstd or uncompressed), streaming from files and refusing a result of any other size before writing; callers verify digests

General-purpose image processing (decode/resize/encode for files and buffers)
lives in [`Bun.Image`](https://bun.com/docs/runtime/image) on the JS side; this
crate only ships the SIXEL encoder because no built-in equivalent exists for
that terminal protocol.

## Usage

```typescript
import { encodeSixelAsync, grep, pdfToMarkdown } from "@oh-my-soup/pi-natives";

// Grep for a pattern
const results = await grep({
	pattern: "TODO",
	path: "/path/to/project",
	glob: "*.ts",
	context: 2,
});

// Find files
const files = await find({
	pattern: "*.rs",
	path: "/path/to/project",
	fileType: "file",
});

// SIXEL encode for a terminal cell box (px), off the JS thread
// (`encodeSixel` is the synchronous form)
const backgroundRgb = 0x202040; // Actual terminal background, packed 0xRRGGBB
const sequence = await encodeSixelAsync(pngBytes, widthPx, heightPx, backgroundRgb);

// Extract PDF text and identify pages that still need OCR
const pdf = await pdfToMarkdown(pdfBytes);
console.log(pdf.markdown, pdf.pagesNeedingOcr);
```

Both SIXEL encoder forms require the terminal background as a fourth argument,
packed as a 24-bit `0xRRGGBB` number. When resizing images with alpha, RGB is
premultiplied before Lanczos filtering so transparent pixels cannot darken or
discolor visible edges. After resizing, the terminal background is composited
without applying alpha twice. Fully transparent pixels remain transparent;
unscaled images retain their existing blending path. Re-encode when the terminal
background RGB changes.

### Search and reflow

In content mode, `grep` accepts `lineRanges: [{ path, startLine, endLine }]`.
Use absolute paths or the searched `scheme://` URLs. Bounds are inclusive and
one-based; omit `endLine` for EOF. Ranges for a file form a union. Other files
are unrestricted. Only eligible matches count toward limits. Context lines
are clipped, but a multiline match is selected by its start and kept intact.

`astMatchGroups({ source, lang, groups })` returns one boolean per group of
alternative patterns, in order. Use `astMatch` instead for exact counts,
locations or diagnostics.

For hard wrapping, `wrapLiteralLine(line, width, tabWidth, lineWidth)` takes
the terminal's measured total `lineWidth` in cells. The TUI wrapper supplies
both width settings and retains whitespace and oversized graphemes.

### Hybrid line diffs

`await diffBatch([{ oldText, newText }, ...])` returns `{ runs, similarity,
usedVulkan }` per pair, in input order. Runs use `diffLines` semantics. Pass
`true` as the second argument to compute only similarity and return empty
runs. Similarity counts each exact line up to its lower frequency on the two
sides, including line endings. Twice that shared UTF-16 length divided by the
combined length gives a score from 0 to 1 (two empty inputs score 1). Moving
lines can change the diff without changing this score. It is not a Git rename
score.

On Windows and Linux, `PI_DIFF_DEVICE=auto` (default) keeps ordinary edits
on CPU. `prewarmDiffGpu()` schedules Vulkan initialization without waiting
for it. Otherwise the first eligible request starts initialization and uses
CPU. `setDiffGpuIdleMs(ms)` adjusts the idle window (default 15 minutes).
After expiry, the next eligible request can warm the device and scratch buffers
again. Warm requests can batch line hashes, exact matching
and overlap counting on the GPU. Rust verifies the matches and computes
ordered runs on CPU. Missing hardware, oversized inputs, a busy auto queue,
or a failed dispatch fall back to CPU.

Set `PI_DIFF_DEVICE=cpu` to disable GPU use, or `vulkan` to request synchronous
initialization and bypass the automatic size thresholds. Check `usedVulkan`
to see which pairs ran there. Set the variable before starting the process.

After editing the diff kernels, regenerate the embedded shader from the repo root:

```bash
dir=crates/diff/src
slangc "$dir/diff.slang" -target spirv -profile spirv_1_3 -fvk-use-entrypoint-name -O3 -o "$dir/diff.spv"
PI_DIFF_DEVICE=vulkan bun run test:rs -- -p oms-diff -E 'test(batch::)'
```

### Word prediction

`spelling.autocomplete: smollm` enables local SmolLM2 completions alongside the
CPU n-gram predictor. `auto` still selects n-gram alone. Run
`oms tiny-models download smollm` to prefetch the checkpoint.

The Rust decoder tries Vulkan on Windows and Linux and Metal on macOS, then
uses CPU if the device is unavailable. Set `PI_SMOLLM_DEVICE=cpu`, `vulkan`
or `metal` before starting the prediction worker to force a backend. Explicit
Vulkan selection reports initialization failures instead of switching to CPU.
The 135M model needs about 522 MiB of Vulkan buffers, including a 360 MiB
storage buffer for its full context. No Slang SDK is needed at runtime.

After editing the Slang kernels, regenerate the embedded module from the repo
root with `slangc` (2026.22.1) and run the hardware parity tests:

```bash
dir=crates/predict/src/smollm/vulkan
slangc "$dir/decoder.slang" -target spirv -profile spirv_1_3 -fvk-use-entrypoint-name -O3 -o "$dir/decoder.spv"
PI_SMOLLM_DEVICE=vulkan bun run test:rs -- -p oms-predict -E 'test(smollm::vulkan_tests)'
```

### Web reader

Use `renderHtml` to convert HTML you already have to Markdown or plain text without making network requests.

```typescript
import { renderHtml } from "@oh-my-soup/pi-natives";

const markdown = await renderHtml(html, {
	baseUrl: "https://example.org/docs/",
	mode: "auto",
});
```

Markdown, reader content selection (`mode: "auto"`), and dropping hidden content are the defaults.
Use `mode: "full"` to keep all visible content.
Set `hidden: "reachable"` to include collapsed sections or `"all"` to include content
that the page cannot reveal. Set `images: false` to skip images in Markdown.
Set `format: "text"` for plain text; `width` defaults to 250 columns.

Use `new Reader(options?)` to read a URL with your own HTTP or browser client:

- `reader.open(url)` returns the first step synchronously.
- For a `"fetch"` step, send the requested URL, method, headers, and optional body,
  and cap the response at `maxBytes`. For a `"browse"` step, load the URL in a
  browser and send back the rendered DOM as a UTF-8 buffer.
- `await reader.resolve(response)` returns the next step. Pass the HTTP status
  (or `0` for a transport error), final URL, header array, and optional body,
  truncation flag, or error. Resolve one step at a time.
- A `"done"` step contains a rendered page, a blob descriptor, or failure
  diagnostics. Keep the response bytes yourself if you need to process a blob.

`Reader` accepts the same rendering options except `baseUrl`, plus `raw` for
decoded source, `browser` to enable browser fallback, and `userAgents` to supply
HTTP user-agent candidates. The host owns redirects, cookies, and network I/O.

### PTY dimensions

`normalizePtyDimensions(cols, rows)` returns `{ cols, rows }` with fractional
values truncated toward zero and dimensions clamped to 20–400 columns and
5–200 rows. It shares the native bounds used by `PtySession.start`,
`startArgv`, and `resize`. Use the returned dimensions when sizing a screen
emulator so its viewport matches the native PTY.

### Lazy Windows path helpers

Import `expandWindowsLongPath` and `getWindowsShortPath` from
`@oh-my-soup/pi-natives/path` when importing a module must not load the native addon.
The addon loads only when a helper is called on Windows; other platforms preserve
the input path without loading it. These helpers change long/8.3 spellings without
resolving symlinks or junctions.

### Embedded resource extraction

`@oh-my-soup/pi-natives/loader-state` exposes the shared extraction helpers for
compiled resources. Call `prepareNativeVersionDir(targetDir)` before
`extractEmbeddedAddons({ targetDir, files })`; the Antigravity transport uses this
path for its embedded target-specific executable.

## Building

```bash
# Build native addon from workspace root (requires Rust)
bun run build

# Type check
bun run check
```

## Architecture

`@oh-my-soup/pi-natives` publishes a small core package plus generated
platform-specific optional dependency packages:

```
crates/natives/       # Rust source (workspace member)
  src/lib.rs             # N-API exports
  src/sixel.rs           # SIXEL terminal-image encoding
  Cargo.toml             # Rust dependencies
native/                  # Core loader files and local/CI native build outputs
  index.js               # Public native export surface
  loader-state.js        # Platform and addon resolution
  embedded-addon.js      # Null embed stub; binary builds replace it in memory
  pi_natives.<platform>-<arch>.node          # Addon build output (local/CI artifact)
npm/<platform>-<arch>/   # Generated at publish time, not committed
  package.json           # @oh-my-soup/pi-natives-<platform>-<arch>
  *.node                 # Only that platform's addon binary
```

The published core package contains only the JS loader, declarations, README,
and `package.json`. Release publishing generates one leaf package per supported
`os`/`cpu` pair and injects those leaves into the core manifest as pinned
`optionalDependencies`, so package managers install only the host platform's
native addon. x64 addons are built for the x86-64-v2 floor; hot
paths pick AVX2 and newer extensions at runtime through CPU-feature detection.
