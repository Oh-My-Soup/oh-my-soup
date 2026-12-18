<p align="center">
  <img src="https://github.com/Oh-My-Soup/oh-my-soup/blob/main/assets/hero.webp?raw=true" alt="Oh My Soup">
</p>

<h1 align="center">Oh My Soup</h1>

<p align="center">
  <strong>A terminal coding agent for work that outlives your terminal.</strong>
</p>

<p align="center">
  Language: <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/Oh-My-Soup/oh-my-soup/releases/latest"><img src="https://img.shields.io/github/v/release/Oh-My-Soup/oh-my-soup?style=flat&colorA=222222&colorB=CB3837" alt="Latest release"></a>
  <a href="https://github.com/Oh-My-Soup/oh-my-soup/actions"><img src="https://img.shields.io/github/actions/workflow/status/Oh-My-Soup/oh-my-soup/ci.yml?style=flat&colorA=222222&colorB=3FB950" alt="CI"></a>
  <a href="https://github.com/Oh-My-Soup/oh-my-soup/blob/main/LICENSE"><img src="https://img.shields.io/github/license/Oh-My-Soup/oh-my-soup?style=flat&colorA=222222&colorB=58A6FF" alt="License"></a>
  <a href="https://github.com/Oh-My-Soup/oh-my-soup/blob/main/packages/coding-agent/CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-keep-E05735?style=flat&colorA=222222" alt="Changelog"></a>
  <a href="https://www.typescriptlang.org"><img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat&colorA=222222&logo=typescript&logoColor=white" alt="TypeScript"></a>
  <a href="https://www.rust-lang.org"><img src="https://img.shields.io/badge/Rust-DEA584?style=flat&colorA=222222&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="https://bun.sh"><img src="https://img.shields.io/badge/runtime-Bun-f472b6?style=flat&colorA=222222" alt="Bun"></a>
  <a href="https://discord.gg/Q8CnpEgmgz"><img src="https://img.shields.io/badge/Discord-5865F2?style=flat&colorA=222222&logo=discord&logoColor=white" alt="Discord"></a>
</p>

**Oh My Soup (`oms`) is a fork of [Oh My Pi (`omp`)](https://github.com/can1357/oh-my-pi).** Both give the agent a Rust-powered shell and search, hash-anchored edits, language servers, a debugger and parallel subagents. OMS adds persistent terminal sessions, Camoufox browsing, dedicated binary analysis tools and project-wide coordination.

[Install](#install) · [Quick start](#quick-start) · [Highlights](#highlights) · [Development](#development)

## How OMS differs from Oh My Pi

| Workflow | Oh My Pi (`omp`) | Oh My Soup (`oms`) |
| --- | --- | --- |
| Managed browser | [WebKit when installed, otherwise Chromium](https://github.com/can1357/oh-my-pi/blob/0ba1ad185a1dc7a8950b5afb99832c53c71d184b/docs/tools/browser.md). | [**Camoufox**](docs/tools/browser.md) by default. Each named tab gets its own Firefox process and profile. Chromium and WebKit remain available. |
| Web search | Google, Ecosia and Mojeek try HTTP first, then Chromium. Provider selection is opt-in. | [Google and Yandex](docs/tools/web_search.md) use Camoufox directly. Pick a provider per call, or use `web/celestial` to combine Brave and DuckDuckGo results without a browser or API key. |
| Native IDA Pro integration | IDA is a backend of the [`dsm` Eval API](https://github.com/can1357/oh-my-pi/blob/0ba1ad185a1dc7a8950b5afb99832c53c71d184b/docs/tools/dsm.md). | A dedicated [**`xd://ida`**](docs/tools/ida.md) tool uses IDALib to open, edit, script and save databases shared by agents in the same project. Requires IDA Pro. |
| Cross-backend analysis | `dsm` uses the configured disassembler. | [`disasm`](docs/tools/disasm.md) lets the agent select IDA, Ghidra or Binary Ninja per request and query each backend with SQL. |
| Object files and live processes | Binary views through `read` and live debugging over DAP. | Dedicated [LLVM `objdump`](docs/tools/objdump.md) and [Frida](docs/tools/frida.md) tools for object inspection and live instrumentation. |
| Tool discovery | Less-used tools appear as Bash commands with `--help`. | [Tool devices](#tools) expose their schemas through `read xd://…` and accept JSON via `write`, without a shell. |
| Remote development | SSH host configuration and `ssh://` file access. | [Named SSH sessions](docs/tools/ssh.md), password authentication, ssh port forwarding, TRAMP paths and a [persistent remote shell](docs/tools/bash.md#ssh-targets) that retains its working directory and variables. |
| Reconnect after an SSH drop | `--resume` reopens a saved session. `--restore` continues interrupted work. | With [`oms service`](docs/cli-reference.md#oms-service) running, the turn keeps going. Reattach from the same directory or join from several terminals at once. |
| Project work | `todo` tracks a session’s checklist. | [Beads](docs/tools/beads.md) tracks dependencies and lets agents claim unblocked issues across sessions. No `bd` install required. |
| Notes and file ownership | `context_notes` keeps an experimental branch notebook. | [Notes](docs/tools/notes.md) can follow a session, project or issue. The [Board](docs/tools/board.md) shares findings, file claims and review requests across worktrees. |
| Scheduled prompts | `/schedule` queues a prompt for a time or reset. | [`/heartbeat`](#scheduling-and-subagents) adds recurring intervals and cron schedules. Pause, resume or cancel jobs with `/heartbeats`. |
| Subagent permissions | Agent definitions specify tools; callers can pass Eval-defined tools. | Set [`toolNames`](docs/tools/task.md) per child to grant a subset of enabled built-ins, extensions, MCP tools and devices. |
| Conversation handoff | `--fork` branches a saved session. | [`agent.fork()`](docs/tools/eval.md) gives a child the current conversation. [`/seance`](docs/tools/task.md#seance) consults a previous session without changing it. |
| Learning from a session | `learn` saves lessons and managed skills. | [`/refine`](#durable-work-beads-notes-refinement) reviews a session, updates project guidance, memories, skills or agent definitions, and records a rollback point. |
| Model instructions | Project prompt files and CLI overrides. | [`/sprompt`](docs/system-prompt-customization.md) binds a file to a provider/model pair. The optional `think` tool is enabled alongside native reasoning by default. |
| Account switching | Stored OAuth accounts rotate automatically. | [`/rotateaccount`](#models-and-prompts) pins the next account for this session and its subagents without changing the global default. |
| Local memory embeddings | Mnemopi shares a detached embedding server across processes. | Each OMS process loads its own model. [Slang](docs/mnemosyne-memory-backend.md#optional-local-gpu-embeddings) tries CUDA, Vulkan, Direct3D 12 or WebGPU where available, with automatic fallback to the native BERT CPU encoder. |
| Background services | A shared daemon handles prediction and blob serving. | Worker threads inside `oms` handle prediction, blob serving, shared LSP routing and Slang inference. Language servers still run separately. |
| TypeScript and shaders | The native TypeScript server uses `tsc` from TypeScript 7+. | OMS prefers [`tsrs`](docs/lsp-config.md) for TypeScript and JavaScript and can launch `slangd` for `.slang` files. |
| Patch placement | Hashline edits reject stale anchors and conflicting ranges. | [`oms-edit`](#edit-engine) also checks ambiguous patch placement and suggests candidate lines instead of guessing. |
| Standalone builds | Bun bundles precompiled bytecode. | [Native host builds](#development) compile to machine code ahead of time and trim unused runtime APIs. Cross-compiled releases and Nix still use the JIT. |
| Distribution | Standalone downloads and npm packages. | [GitHub release binaries](#distribution) only, with a separate AVX2 build for Windows x64. No npm release. |

Comparison: [Oh My Pi 19.7.1](https://github.com/can1357/oh-my-pi/tree/745aa29ba5db65fc6d744c539f344581a7f47d78) and [Oh My Soup 19.7.1](packages/coding-agent/CHANGELOG.md#1971---2026-12-17).

<p align="center">
  <img src="assets/screenshots/01-agent-loop.webp" width="49%" alt="One oms turn: it reads src/http/retry.ts, shows an edit diff adding parseRetryAfter, runs bun test (8 pass, 0 fail) and summarizes the fix.">
  <img src="assets/screenshots/02-subagents.webp" width="49%" alt="oms task card fanning a release audit out to four subagents; one has reported a blocker while three are still running.">
</p>

<details>
<summary>More screenshots: debugger, ask forms, model hub</summary>
<br>
<p align="center">
  <img src="assets/screenshots/03-debugger.webp" width="32%" alt="oms launches a crashing C binary under gdb, stops on the segfault in frame_checksum, evaluates the frame and explains the missing bounds check.">
  <img src="assets/screenshots/04-ask-form.webp" width="32%" alt="oms ask form in the terminal: radio options with the recommended answer preselected, a number field and checkboxes.">
  <img src="assets/screenshots/05-model-hub.webp" width="32%" alt="oms /model hub listing providers and models with reasoning, context window and price.">
</p>
</details>

## Contents

- [How OMS differs from Oh My Pi](#how-oms-differs-from-oh-my-pi)
- [Install](#install)
- [Quick start](#quick-start)
- [Highlights](#highlights)
- [Features](#features)
- [Tools](#tools)
- [Models and providers](#models-and-providers)
- [Search backends](#search-backends)
- [Interfaces](#interfaces)
- [Slow first launch on Windows](#slow-first-launch-on-windows)
- [Project inputs and trust](#project-inputs-and-trust)
- [Development](#development)
- [Monorepo](#monorepo)
- [Contributing](#contributing)
- [License](#license)

## Install

**macOS / Linux**

```sh
curl -fsSL https://raw.githubusercontent.com/Oh-My-Soup/oh-my-soup/main/scripts/install.sh | sh
```

**Windows (PowerShell)**

```powershell
irm https://raw.githubusercontent.com/Oh-My-Soup/oh-my-soup/main/scripts/install.ps1 | iex
```

**Homebrew**

```sh
brew install pickpocket/tap/oms
```

**Pinned versions (mise)**

```sh
mise use -g github:Oh-My-Soup/oh-my-soup
```

**Nix**

```sh
# Run without installing
nix run github:Oh-My-Soup/oh-my-soup

# Or install into the active profile (Nix < 2.30: `nix profile install`)
nix profile add github:Oh-My-Soup/oh-my-soup
```

Flake consumers can use `packages.<system>.oms`, `overlays.default`, `nixosModules.default`, or `homeManagerModules.default` on `x86_64-linux`, `aarch64-linux`, `x86_64-darwin`, and `aarch64-darwin`. The Nix package builds the Rust addon and the CLI from source. A Home Manager configuration can install OMS and own its settings declaratively:

```nix
{
  inputs.oms.url = "github:Oh-My-Soup/oh-my-soup";

  # In your Home Manager module:
  imports = [ inputs.oms.homeManagerModules.default ];
  programs.oms = {
    enable = true;
    settings.startup.quiet = true;
  };
}
```

The installers, Homebrew, and mise download the same self-contained binary from the [GitHub release](https://github.com/Oh-My-Soup/oh-my-soup/releases/latest) for macOS, Linux (glibc and musl), and Windows, x64 and arm64. On Windows x64 the installer tries the AVX2 build first and falls back to the baseline build when the CPU cannot run it. There is no npm package for this fork; `bun install -g` / `npm install -g` are not install paths here.

The installers check SHA-256 before installation. Pin a release with `--ref v<version>` (PowerShell: `-Ref v<version>`).

The shell and PowerShell installers also provision LLVM `llvm-objdump`, `llvm-objcopy`, and their runtime libraries in OMS's local tools directory for the `objdump` tool; source setup and trusted package postinstall do the same. Homebrew, mise, Nix, and direct-binary installs need `oms setup objdump` afterward. Managed bundles cover Linux GNU/musl x64/arm64, macOS 14+ x64/arm64, and native Windows x64/arm64. See [objdump installation](docs/tools/objdump.md#availability-and-invocation) for status checks and Bun lifecycle trust.

> **Alpine / musl:** the prebuilt musl binary links `libstdc++`/`libgcc` dynamically. Install them first: `apk add libstdc++ libgcc`.

> **LLVM tools on GNU/Linux:** managed object inspection also needs host zlib and libgcc runtime libraries. Setup reports missing libraries without installing OS packages; see the [platform prerequisites](docs/tools/objdump.md#availability-and-invocation).

> **mise:** `oms` lands on PATH once mise is active in your shell (`mise activate` in your rc file, or the shims directory on PATH).

## Quick start

```sh
cd your-project
oms
```

First run opens a short setup wizard: pick a model, sign in or paste a key, done. Type a request at the prompt; tool calls render as cards in the transcript. `/model` swaps models mid-session, `/help` lists commands, `Ctrl+P` cycles the models configured for the active role.

One-shot mode skips the TUI:

```sh
oms -p "explain src/parser.ts"
```

Shell completions are generated from the live command metadata, so they never drift from the CLI:

```sh
eval "$(oms completions zsh)"    # zsh, add to ~/.zshrc
eval "$(oms completions bash)"   # bash, add to ~/.bashrc
oms completions fish > ~/.config/fish/completions/oms.fish
```

## Highlights

These are the commands, tools and settings behind common OMS workflows. See [Features](#features) for the core agent capabilities shared with Oh My Pi.

### Reverse engineering and binaries

**Native IDA Pro integration.** When OMS finds an IDA Pro installation with IDALib, it exposes [`xd://ida`](docs/tools/ida.md) and IDA views in `read`. Agents in the same project can work on the same open database. Use the dedicated tool for renames, comments, type declarations and IDAPython, or `disasm` for queries across different backends.

**`disasm`: IDA, Ghidra and Binary Ninja through one tool.** Select a backend per request, open a binary or an existing database, and query functions, cross-references, symbols and types with backend-specific SQL. `xd://disasm` also supports IDAPython, Ghidra Java and Binary Ninja Python.

- **IDA:** IDA Pro with IDALib and Python 3.12+. `disasm.ida.installDir` overrides discovery. OMS provisions a pinned [ida-bridge](https://github.com/cellebrite-labs/ida-bridge) runtime in a private environment.
- **Ghidra:** Ghidra and JDK 21+. Set `disasm.ghidra.installDir` and `disasm.ghidra.javaHome` or `GHIDRA_INSTALL_DIR` and `JAVA_HOME`.
- **Binary Ninja:** a headless-capable Python API. Set `disasm.binaryNinja.installDir` or `BINARYNINJA_INSTALL_DIR`.

```json
{ "action": "open",  "backend": "ghidra", "file": "./sample.exe" }
{ "action": "query", "target": "ghidra-1", "sql": "SELECT name, entry FROM functions WHERE name LIKE 'main%'" }
```

Reference: [disasm](docs/tools/disasm.md), [Binary Ninja backend](docs/tools/disasm-binaryninja.md).

**`frida`: live instrumentation.** Attach to or spawn a process on `local`, `usb`, or `remote` devices, `load` a JavaScript agent, `call` its RPC exports, `hook` native functions with argument and backtrace capture, enumerate `modules`/`exports`/`symbols`/`threads`, and `read`/`write`/`scan` memory. Sessions persist in one process-wide Python worker that OMS provisions itself (`frida.python` picks the interpreter; the pinned `frida` package installs into a private venv). On by default (`frida.enabled`), mounted as `xd://frida`. Reference: [frida](docs/tools/frida.md).

**`objdump`: read-only object inspection.** `headers`, `sections`, `symbols`, `disassemble`, `relocations`, `contents`, and `info` over local executables, objects, and libraries through LLVM `llvm-objdump`, plus `raw: true` to disassemble bare bytes (via `llvm-objcopy`). The release installers provision the LLVM bundle; otherwise run `oms setup objdump`. Available whenever `llvm-objdump` resolves. Reference: [objdump](docs/tools/objdump.md).

### Remote hosts and sessions that outlive the terminal

**`ssh` device and SSH-targeted tools.** `xd://ssh` opens, lists, and closes named sessions (`connect` with `[user@]host[:port]`, agent/default-key auth, a key file, or a password). Every session or `ssh.json` host is then a target for the rest of the toolset: `bash` takes `target: "<session-or-host>"` (or a TRAMP-style cwd `/ssh:user@host#port:/path`) and keeps one POSIX shell per destination so variables, functions, and cwd survive between commands; `read`, `write`, and search accept `ssh://<name>/<path>` and TRAMP paths. `/ssh add --password` and `oms ssh add --password` store password hosts. Needs an OpenSSH client on `PATH`. Reference: [ssh](docs/tools/ssh.md), [bash](docs/tools/bash.md).

**`oms service`: a persistent session host.** `oms service install` registers a per-user, per-profile terminal host (a [WinSW](https://github.com/winsw/winsw)-wrapped Windows service, or a systemd user unit on Linux with lingering enabled when permitted); `start`/`stop`/`status`/`uninstall` manage it; `run` hosts it in the foreground on any platform. While it runs, a plain `oms` in a TTY attaches to the persistent session for the current directory, several terminals can attach to the same session at once, `Ctrl+]` detaches one handle, and an SSH drop no longer ends the turn. `/resume` and `oms --resume` list service-owned sessions as **in progress** and attach to their live runtime; `oms --standalone` keeps the old one-process behavior. Reference: [`oms service`](docs/cli-reference.md#oms-service).

### Durable work: Beads, notes, refinement

**`beads`: a native issue graph.** Dependency-aware issues, atomic claims (`update` with `claim: true`), and persistent project memories in `.beads/oms-beads.sqlite`, with deterministic JSONL snapshots that `sync` through an isolated `oms-beads` Git branch so your working branch is never touched. Ops: `init`, `ready`, `blocked`, `list`, `show`, `create`, `update`, `close`, `dep_add`, `dep_tree`, `prime`, `memory`, `remember`, `stats`, `index`, `sync`. No `bd` CLI required. The system prompt separates durable Beads work from the current-turn `todo` checklist; `beads.eager` controls the startup/post-compaction reminder. On by default (`beads.enabled`), mounted as `xd://beads`. Reference: [beads](docs/tools/beads.md).

**`notes`: exact reference state that survives compaction.** `set`/`list`/`delete`/`clear` keyed notes in three scopes: `session` (private notebook, 32 notes / 16,000 characters, restored after compaction, resume, and handoff), `project`, and `issue` (shared through Beads). `/notes` shows, searches (`/notes search`, semantic via the `smol` role), edits in `$EDITOR`, or re-injects them; parents read a child's notebook at `agent://<id>?view=notes`. Reinjection cadence lives under `notes.*` (`injectAfterCompaction`, `injectCadence`, token and window thresholds). Top-level tool, on by default (`notes.enabled`). Reference: [notes](docs/tools/notes.md).

**[`board`](docs/tools/board.md): coordination across worktrees.** Post findings, mark files you’re working on and request review. The Board records who is working where; Beads tracks which issues are ready or blocked.

**`/refine`: audited self-improvement.** `/refine [focus]` runs one model pass over the recent trajectory and applies structured additions, updates, or removals to the project's prompt notes (the managed block in `.oms/AGENTS.md`), learned memories, managed skills, and stored subagent specs. Every pass is logged to `~/.oms/agent/refinement/<project>/refinements.jsonl` with before/after state; `/refine log` lists passes and `/refine rollback <id>` restores one. The base system prompt is off-limits to the refiner.

### Scheduling and subagents

**`/heartbeat`: scheduled prompts.** `/heartbeat <schedule> <prompt> [--steer|--follow-up]` queues a one-shot or recurring prompt in the owning session: `in 10m`, `every 5m`, `at <ISO time>`, `@hourly`/`@daily`/`@weekly`/`@monthly`, or a five-field cron expression. Idle sessions start a turn; busy ones get the prompt as a steer or follow-up. Jobs persist in `scheduled-prompts.json` next to the session, and after a restart an overdue job fires once instead of replaying every missed slot. `/heartbeats list|pause|resume|cancel <id|all>` manages them; `scheduledPrompts.maxJobs` caps a session at 8.

**Per-spawn model and tool grants.** `task` items take `model` (`provider/model-id`, a bare model id, or a role like `smol`) and `toolNames` (an explicit subset of the parent's enabled tools, including mounted devices, custom tools, and MCP tools; `[]` grants only the completion transport). The grant is recorded in the child's journal, so parked or restarted subagents come back with the same ceiling. In eval, `agent(prompt, { toolNames })` / `agent(prompt, tool_names=[...])` do the same.

**`agent.fork()`.** `await agent.fork(prompt, options)` in JavaScript or `agent.fork(prompt, **options)` in Python starts a subagent from a snapshot of the parent's active conversation branch, captured at the call, with its own history, billing, and kernels. The child inherits the context without later parent turns or sibling branches. Reference: [eval](docs/tools/eval.md).

**[`/seance`](docs/tools/task.md#seance).** Ask a question of an earlier session by ID or path. The consult reads the saved transcript and its artifacts without appending to the original session.

### Models and prompts

**Per-model prompt files.** `/sprompt set <file>` binds an external prompt file to the active provider/model and substitutes it for that model's system prompt; `/sprompt toggle` suspends the binding, `/sprompt clear` removes it, bare `/sprompt` lists bindings (`systemPromptFiles` in config). `systemPromptPlacement` (`auto` | `system` | `first-turn`) decides whether the prompt travels on the native instruction channel or as a synthetic first user turn; `auto` relocates it for models the catalog marks as having no system channel.

**`/rotateaccount <provider>`.** Pins the next stored OAuth account for a provider to the current session (wrapping around), without changing the global default. Subagents inherit the pin.

**`think` on by default.** The hidden `think` scratchpad tool is available in every session as an optional side channel next to native provider reasoning (`thinkingTool.enabled`), instead of only in external-thinking mode.

### Browser and web search

**[Camoufox](https://camoufox.com) is the default managed [browser](docs/tools/browser.md).** OMS installs it under `~/.oms/camoufox` on first use and controls it over WebDriver BiDi. Each named tab has a separate profile. Choose `app: "chromium"` for managed downloads, tracing or other CDP-only features.

**[Web search](docs/tools/web_search.md)** uses a separate Camoufox session for Google and Yandex. Ecosia and Mojeek try HTTP first and fall back to Camoufox. `web_search` accepts a `provider` for a single call and makes up to three attempts per candidate, skipping retries on empty results.

### Edit engine

`oms-edit` refuses ambiguous or unprovable patch placements before writing anything: repeated context, overlapping fuzzy matches, hunks whose order cannot decide placement, and insertions that would move statements to another construct all come back as a refusal listing candidate lines with suggested `@@` anchors, and the file is untouched. A cargo-fuzz workspace (`hashline_semantic`, `hashline_stream`) under `crates/edit/fuzz` checks the hashline parser, streamed previews, and apply atomicity; see [Development](#development).

### Distribution

- **Standalone binaries only.** Releases ship nine executables (`oms-darwin-{arm64,x64}`, `oms-linux-{arm64,x64}`, `oms-linux-musl-{arm64,x64}`, `oms-windows-{arm64,x64}.exe`, plus `oms-windows-x64-modern.exe` built for AVX2) with `SHA256SUMS.txt` and the browser relay extension. Nothing is published to npm; the installers, `oms update`, Homebrew, and mise all resolve GitHub releases. `oms update --canary` tracks prereleases and `update.auto` installs discovered updates in the background on compiled builds.
- **Install verification in CI.** `verify-install.yml` runs every documented install method against the published release on Linux x64/arm64, Alpine, macOS arm64/Intel, and Windows; the main pipeline runs on hosted runners with Bazel disk caches and updates the `pickpocket/homebrew-tap` formula after the macOS binary is verified.
- **Branding.** The `soup` theme, the noodle-bowl pixel logo, and a Discord invite at startup.

## Features

- **In-process tools.** ripgrep, glob, find, and the bash 5.3 engine with in-process command-line utilities (coreutils, findutils, sed, jq, ripgrep-backed grep, fd, diff, moreutils, process control) are linked into the binary. No fork/exec per call, no missing binaries on Windows.
- **Hashline edits.** The model anchors edits to content hashes instead of retyping lines. Stale anchors reject the patch before it corrupts anything. On the [edit benchmark](https://blog.can.ac/2026/02/12/the-harness-problem/), this format took Grok Code Fast 1 from 6.7% to 68.3% pass rate.
- **LSP on every write.** Renames go through `workspace/willRenameFiles`, so re-exports and barrel files update before the file moves. Diagnostics, references, and code actions are first-class tool calls.
- **A real debugger.** `debug` speaks DAP to lldb, gdb, delve, debugpy, and rdbg: breakpoints, stepping, stack, variables, memory.
- **Subagents with typed results.** `task` fans work out to parallel workers, optionally in isolated worktrees, and returns schema-validated objects. `Alt+A` or `/hub` opens the [Agent Hub](docs/agent-hub.md) to watch, steer, revive, or kill any of them.
- **A second model watching.** Pair an advisor model and it reviews every turn on its own context, injecting notes or blockers inline.
- **Sessions you can hand off.** `/collab` puts the live session on a relay and prints a link plus QR code. Read-write to pair, read-only to demo. Frames are sealed client-side. See [collab](docs/collab.md).
- **Memory between sessions.** The agent stores facts and lessons mid-run and loads a compressed mental model on the next session's first turn. Pick the engine with `memory.backend` (local, Hindsight, or Mnemopi). Project-scoped. See [memory](docs/memory.md).
- **GitHub as a filesystem.** `read pr://1428` returns the same shape as `read src/foo.ts`. Diffs, issues, skills, and subagent outputs resolve through the same internal URL schemes every FS tool already accepts.
- **Merge conflicts as URLs.** Write `@theirs`, `@ours`, or `@base` to `conflict://N` and the file resolves. `conflict://*` for all of them.
- **Preview, then accept.** `ast_edit` stages structural rewrites as a _(proposed)_ card; a one-line reason written to `xd://resolve` applies them atomically.
- **Your existing project config works.** Rules, skills, commands, and MCP servers are read in place from the project files your team already committed: `AGENTS.md`, `CLAUDE.md`, `.claude`, `.codex`, `.opencode`/`opencode.json`, and `.agents`. Other tools' home-directory config is never read; if you relied on it, a one-time prompt offers to copy or symlink it into `~/.oms/agent`.
- **Time-traveling stream rules.** A regex match on the output aborts the stream mid-token, injects the matching rule, and retries from the same point. Course correction without paying context tax every turn.
- **Code review with a verdict.** [/review](docs/slash-command-internals.md#15-bundled-command-note-review) spawns reviewer subagents over a branch, commit, or the working tree and ranks findings P0–P3 with confidence; `/annotate` lets you pin notes to diff lines first.
- **`oms commit`.** Splits unrelated changes into dependency-ordered atomic commits with validated messages; lock files are excluded from analysis.
- **Prompt controls.** `ultrathink`, `orchestrate`, and `workflowz` as standalone words in prose opt a turn into deeper reasoning, parallel delegation, or a deterministic multi-subagent workflow. See [Magic keywords](docs/magic-keywords.md).
- `chillax` — request brief reasoning; on models with per-message effort, drop thinking to the lowest effort, even mid-turn.
- **Session controls.** `/vibe` enters [Vibe mode](docs/vibe-mode.md); `/fresh` resets provider stream state without touching the transcript ([session operations](docs/session-operations-export-share-fork-resume.md#fresh)).

## Tools

Pin the active tool set with `--tools read,edit,bash,...`. With `tools.xdev` on (the default), rarely used tools mount as `xd://` devices: `read xd://` lists them, `read xd://<tool>` shows docs and schema, `write xd://<tool>` runs one.

| Group | Tools |
| --- | --- |
| Files and search | `read` (files, dirs, archives, SQLite, PDFs, notebooks, URLs, `ssh://`, internal schemes), `write`, `edit`, `ast_edit`, `ast_grep`, `grep`, `glob`, `find` |
| Runtime | `bash` (persistent sessions, PTY, background jobs, SSH targets), `eval` (persistent Python + JS kernels with tool re-entry), `ssh` |
| Local execution | [`environment`](docs/tools/environment.md) (resolve toolchains for `bash` or `bench`), [`bench`](docs/tools/bench.md) (compare outputs and measure interleaved runs), [`digest`](docs/tools/digest.md) (group and compare saved output) |
| Code intelligence | `lsp`, `debug`, `security_scan` |
| Workspace | [`survey`](docs/tools/survey.md) (map dependencies and choose files to read), [`changes`](docs/tools/changes.md) (review uncommitted work by agent, symbol and verification status) |
| Change analysis | [`slice`](docs/tools/slice.md) (read a symbol; `inspect:true` adds type evidence and selected consumers), [`impact`](docs/tools/impact.md) (trace downstream consumers and tests), [`context`](docs/tools/context.md) (refresh changed or unseen lines) |
| Verification | [`verify`](docs/tools/verify.md) (plan or run affected checks; `gate:true` covers formatting, lint, types and focused tests), [`contract`](docs/tools/contract.md) (share and check TypeScript APIs), [`probe`](docs/tools/probe.md) (replay reads and verification plans on disposable files) |
| Binaries | `ida`, `disasm`, `frida`, `objdump` |
| Coordination | `task`, `wait`, `todo`, `ask`, `new_context`, `context_notes`, `board` |
| Durable state | `beads`, `notes` |
| Memory and skills | `checkpoint`, `rewind`, `retain`, `recall`, `reflect`, `memory_edit`, `learn`, `manage_skill` |
| Web and media | `web_search`, `github` |

Hidden tools `think`, `yield`, and `goal` are available without appearing in the catalog. The eval kernels also expose [`browser`](docs/tools/browser.md) (Camoufox by default; optional Chromium, WebKit, CDP, or your own Chrome through the relay), `computer` (windows, screenshots, native input, AX tree, clipboard), and the custom tools `generate_image` and `tts`.

Setting-gated, off by default: `github`, `security_scan`, `generate_image`, `tts`, `checkpoint`, `rewind`, and the memory tools (`retain`/`recall`/`reflect`/`memory_edit`, per `memory.backend`). `ssh` and `objdump` appear when their executables resolve.

`web_search` chains dozens of providers (Perplexity, Gemini, Kagi, Brave, SearXNG, DuckDuckGo, Yandex, Keenable, Sofya, and more) through the `web` model role and hands result URLs to `read`, which converts GitHub, package registries, arXiv, Stack Overflow, and docs sites into structured markdown with anchors intact. Reference: [web_search](docs/tools/web_search.md).

Full reference: [tool guides](docs/tools).

## Models and providers

Sixty-plus providers, one `/model` picker. Ten chat roles route work by intent: `default` for normal turns, `smol` for cheap fan-out, `slow` for deep reasoning, `plan`, `commit`, `vision`, `task`, `advisor`, `tiny`, and `memory`; the kind roles `image`, `web`, `speech`, `dictation`, and `judge` pick non-chat models. Override at launch with `--smol`, `--slow`, or `--plan`; cycle the configured models for the active role with `Ctrl+P`.

Auth tags: `oauth` signs in with your provider account, `plan` routes through a coding-plan subscription, `local` runs against a local server with the key optional, `cookie` reuses a browser session.

<details>
<summary><strong>Provider list</strong></summary>

**Direct APIs and gateways:** Anthropic `oauth` · OpenAI · OpenAI Codex `oauth` · Google Gemini · Google Vertex · Google Antigravity `oauth` · xAI · SuperGrok `oauth` · DeepSeek · Mistral · Groq · Cerebras · SambaNova · Fireworks · Together · Modular · Baseten · Chutes · DeepInfra · Hugging Face · NVIDIA · Meta · Inception · Amazon Bedrock · Azure OpenAI · SiliconFlow · GMI Cloud · CoreWeave · Sakana AI · Command Code · Charm Hyper · Zerobounds · StepFun · Helmcode · OpenRouter · Synthetic · Vercel AI Gateway · Cloudflare AI Gateway · Wafer Serverless · Scaleway · Otari

**Coding plans (`/login` attaches the session):** Cursor `oauth` · GitHub Copilot `oauth` · GitLab Duo · Devin `oauth` · Kimi Code `plan` · Moonshot · MiniMax Coding Plan `plan` · MiniMax Coding Plan CN `plan` · Alibaba Coding Plan `plan` · Qwen Portal `oauth` · Z.AI / GLM Coding Plan `plan` · Zhipu Coding Plan `plan` · Xiaomi MiMo · Qianfan · Umans `plan` · NanoGPT · Novita · Venice · Kilo · ZenMux · OpenCode Go · OpenCode Zen

**Self-hosted (key optional):** Ollama `local` · Ollama Cloud · LM Studio `local` · llama.cpp `local` · vLLM `local` · LiteLLM

</details>

Custom OpenAI-compatible providers go in `~/.oms/agent/models.yml`:

```yaml
providers:
   spark:
      baseUrl: http://192.168.10.223:8000/v1
      api: openai-completions
      apiKey: dummy
      models:
         - id: minimax-m3
           name: MiniMax M3
           contextWindow: 100000
           maxTokens: 32000
```

`oms models spark` verifies discovery. Then run `oms setup` and choose the model in the default-model step, use `/model` in a session to assign it to the `default` role, or preconfigure `modelRoles.default: spark/minimax-m3` in `~/.oms/agent/config.yml`. Declared APIs can be any of `openai-completions`, `openai-responses`, `openai-codex-responses`, `azure-openai-responses`, `anthropic-messages`, `bedrock-converse-stream`, `google-generative-ai`, `google-gemini-cli`, `google-vertex`, `typesafe`, or `openrouter-decisions`.

To preconfigure the default without the picker, add the selector to `~/.oms/agent/config.yml`:

```yaml
modelRoles:
   default: spark/minimax-m3
```

### Four knobs that make routing useful

- **Custom providers** — Declare anything that speaks `openai-completions`, `openai-responses`, `openai-codex-responses`, `azure-openai-responses`, `anthropic-messages`, `bedrock-converse-stream`, `google-generative-ai`, `google-gemini-cli`, `google-vertex`, `typesafe`, `openrouter-decisions`, `openai-decisions`, or `workers-ai-systemone` (the judge APIs) in `~/.oms/agent/models.yml`.
- **Fallback chains** — Per-role or per-model chains under `retry.fallbackChains`. When the primary throws 429s or hits a quota wall, the next entry takes the rest of the turn — restored on cooldown.
- **Path-scoped models** — Scope `enabledModels` and `disabledProviders` entries to a `path:` prefix to pin a different model set on one repo without touching the global config. Scoped entries cover the path and everything under it.
- **Round-robin credentials** — Stack API keys per provider and the runtime rotates with session affinity and per-credential backoff. Useful when one key would burn its quota by lunch.

See [providers](docs/providers.md) and [models](docs/models.md) for the full configuration reference.

## Search backends

`web_search` is built in, not bolted on. `auto` walks the available provider chain; pin one by name if you already pay for it. Behind every hit, site-aware extraction turns GitHub, registries, arXiv, Stack Overflow, and docs into structured markdown — anchors and link targets survive.

### Search providers

Representative backends are listed below. Pin one, or let `auto` walk the chain in order; see the [full reference](docs/tools/web_search.md) for all engines and grounded providers.

| provider     | auth                                      |
| ------------ | ----------------------------------------- |
| `auto`       | chain                                     |
| `perplexity` | `PERPLEXITY_API_KEY` (anonymous fallback) |
| `gemini`     | oauth                                     |
| `anthropic`  | oauth                                     |
| `codex`      | oauth                                     |
| `xai`        | oauth or `XAI_API_KEY`                    |
| `zai`        | `ZAI_API_KEY`                             |
| `exa`        | `EXA_API_KEY` (or mcp)                    |
| `tinyfish`   | `TINYFISH_API_KEY`                        |
| `keenable`   | `KEENABLE_API_KEY` (keyless fallback)     |
| `sofya`      | `SOFYA_API_KEY`                           |
| `jina`       | `JINA_API_KEY`                            |
| `kagi`       | `KAGI_API_KEY`                            |
| `tavily`     | `TAVILY_API_KEY`                          |
| `firecrawl`  | `FIRECRAWL_API_KEY` (keyless fallback)    |
| `brave`      | `BRAVE_API_KEY`                           |
| `kimi`       | `/login kimi-code` or search key          |
| `parallel`   | `PARALLEL_API_KEY`                        |
| `synthetic`  | `SYNTHETIC_API_KEY`                       |
| `searxng`    | self-hosted                               |
| `duckduckgo` | no key                                    |
| `celestial`  | no key (Brave + DuckDuckGo, native addon) |
| `startpage`  | no key                                    |
| `google`     | no key (browser)                          |
| `yandex`     | no key (browser)                          |
| `ecosia`     | no key (browser)                          |
| `mojeek`     | no key (browser)                          |
| `public`     | no key (browser-backed engines, consolidated) |

Exa also accepts a stored API key through `/login exa`; explicit keyless selection uses the public MCP fallback.

### Specialised handlers

The agent gets structured content, not stripped HTML.

- **Code hosts** — github, gitlab
- **Package registries** — npm, PyPI, crates.io, Hex, Hackage, NuGet, Maven, RubyGems, Packagist, pub.dev, Go packages
- **Research sources** — arxiv, semantic scholar
- **Forums** — stack overflow, reddit, hn
- **Docs** — mdn, readthedocs, docs.rs

Pages convert to markdown with link structure intact. The agent can cite, follow, and quote without losing anchors.

## Interfaces

- **Interactive.** `oms` runs the TUI. Tool calls render as cards, edits preview before they land, and ambiguity routes through the `ask` tool: HTML form follow-ups with radios, checkboxes, selects, and text, with the agent's recommendation preselected. With `oms service` running, the TUI attaches to a persistent session instead of owning the process.
- **One-shot.** `oms -p "<prompt>"` answers and exits; `--mode json` streams structured output.
- **RPC.** `oms --mode rpc` accepts newline-delimited JSON commands over stdio and emits protocol responses and events; agent-invoking prompts complete with a `prompt_result` frame. `--mode rpc-ui` also routes tool cards, selectors, and dialogs as `extension_ui_request` frames; `--no-ui` runs extensions headless so dialogs fall back to defaults. Clients for Go, Python, and Rust live under [`sdk/`](sdk). See the [RPC protocol](docs/rpc.md).
- **ACP.** `oms acp` speaks the Agent Client Protocol to editors such as Zed: reads and writes route through the editor (`fs/read_text_file`, `fs/write_text_file`), shells open in the editor's terminal, and destructive tools wait on `session/request_permission`.
  The same forms surface over ACP as elicitations, so editors get them without writing a dialog.
- **SDK.** `@oh-my-soup/pi-coding-agent` embeds the session in a Node or Bun process (from a source checkout or a linked workspace; it is not on npm). See [docs/sdk.md](docs/sdk.md).

```ts
import { ModelRegistry, SessionManager, createAgentSession, discoverAuthStorage } from "@oh-my-soup/pi-coding-agent";

const auth = await discoverAuthStorage();
const models = new ModelRegistry(auth);
await models.refresh();

const { session } = await createAgentSession({
	sessionManager: SessionManager.inMemory(),
	authStorage: auth,
	modelRegistry: models,
});
await session.prompt("list .ts files");
```

![oms ask form in the terminal: radio options with the recommended answer preselected, a number field and checkboxes.](assets/screenshots/04-ask-form.webp)

## Slow first launch on Windows

`oms` is one large executable (roughly 200–275 MB depending on platform: the Bun runtime plus the Rust native core). The first launch after every reboot pays two costs a warm launch does not: the file must be read from disk into cache, and Windows Defender rescans it on first execution of the boot session. That can add ~5-10 seconds on the first run, dropping to a couple of seconds afterward.

If that first hit bothers you, exclude the binary from real-time scanning (weigh this yourself; it tells Defender to trust everything this file does):

```powershell
Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\oms\oms.exe"
```

The installer strips the download's Mark-of-the-Web, which avoids the separate SmartScreen stall on freshly installed or updated binaries. If you installed before that change or copied the exe by hand, run `Unblock-File $env:LOCALAPPDATA\oms\oms.exe` once.

## Project inputs and trust

Opening a repository loads its project inputs by design: settings, extensions, hooks, tools, commands, skills, rules, and project MCP configuration. To exclude project `.mcp.json` for one invocation, pass `--config <file>` pointing at a YAML overlay with nested keys (a flat `mcp.enableProjectConfig: false` line is ignored):

```yaml
mcp:
   enableProjectConfig: false
```

Use `--no-extensions` to skip ambient extension discovery; or use `--trusted-extension /absolute/path/to/file.ts` for an exact extension allowlist. `--no-tools` disables built-in tools, but project tool modules remain a separate discovery surface. These flags narrow inputs without changing the repository-trust model.

## Development

Source development requires Bun ≥ 1.4.4.

Fresh clones need workspace deps and the local Rust addon:

```sh
bun setup     # install workspaces + build @oh-my-soup/pi-natives
bun dev       # run the CLI from source
```

| Script | What it does |
| --- | --- |
| `bun setup` | Install Bun workspaces and build the native addon |
| `bun dev` | Run `oms` from source |
| `bun dev -- --version` | Non-interactive smoke check |
| `bun check` | Typecheck (never use `tsc` directly) |
| `bun run build:native` | Rebuild the Rust/N-API addon after crate changes |
| `bun --cwd=packages/coding-agent run build` | Build the host executable at `packages/coding-agent/dist/oms` (`oms.exe` on Windows) with Bun's [ahead-of-time compiler](https://bun.com/docs/compiler/aot), production minification and [unused runtime API trimming](https://bun.com/docs/compiler/size) |
| `bun run test:rs` | Rust tests (`cargo nextest` plus a doctest pass) |
| `bun run gen:compat` | Recompile the KDL model-policy tree into `rules.json` |
| `bash crates/edit/fuzz/run.sh smoke 50` | Regenerate fixture-based edit seeds, sample staging success, and run both coverage-guided fuzz targets |

After `bun setup`, the default binary build requires Bun with `--aot` and `--trim` support. Use Bun canary if your version lacks those flags. Windows builds use Visual Studio C++ Build Tools with the Windows SDK, CMake, Ninja, LLVM and (on x64) NASM. No WSL is required. Run `packages/coding-agent/dist/oms --smoke-test` to check the embedded assets and workers.

Bun AOT only builds for the host. Leave `CROSS_TARGET` and `BUN_COMPILE_EXECUTABLE_PATH` unset for AOT. Explicit cross-target builds (including the release matrix) and Nix's custom runtime template still use the deprecated JIT build.

For a hosted build, select **Actions → Build native OMS binary → Run workflow** and choose a native runner. The workflow uses Bun canary, builds the native addon and transport, and uploads the smoke-tested executable as a seven-day artifact (`.exe` on Windows, `.tar.gz` on Linux and macOS). It does not publish a release.

Nix users get the pinned toolchains and native build dependencies with `nix develop`; `bun run gen:nix` regenerates `nix/bun.nix` after dependency changes.

The `relay/` submodule holds oms-relay, the collab relay server and browser client. It is private to the Oh My Soup organization: a normal clone skips it, and everything else builds and tests without it. Org members fetch and build it with `bun run relay:init` and `bun run relay:build`.

Edit fuzzing requires `cargo-fuzz`, the repo-pinned nightly from `rust-toolchain.toml` with `rust-src` (`rustup component add rust-src --toolchain <channel>`), and a C++ compiler. On Windows, use Git Bash and add Visual Studio's C++ AddressSanitizer runtime directory to `PATH`. Always invoke the script through `bash`; `bash crates/edit/fuzz/run.sh help` lists every command: `fuzz hashline_semantic 600` (or `hashline_stream`) runs a bounded campaign, `sample semantic --trials 3 --cases 300 --seed 1` reports the staging-success rate, `reduce semantic <artifact>` shrinks a failure into a runnable `.fixture.json`, and `keep semantic <artifact>.min` retains it for replay and promotion into `tests/fixtures/hashline/`.

Build and smoke-test the distributable Nix package with `nix build .#oms`. Wayland screencast support is off by default (linking libpipewire adds ~750 MB of runtime closure); enable it with `oms.override { withWaylandScreencast = true; }`. Release builds link `pi-natives` with fat LTO; `oms.override { withFatLto = false; }` uses thin LTO for much faster local rebuilds. Rust dependencies and the native addon build in separate derivations, so Rust edits reuse compiled dependencies and TypeScript edits reuse the addon. `nix/bun.nix` is generated only when `bun.lock` changes; releases regenerate it automatically. For dependency changes, run:

```sh
bun run gen:nix
```

`PI_TIMING=x oms` prints a startup timing tree and exits; `PI_DEBUG_STARTUP=1` streams phase markers to stderr, which names the stuck phase if startup ever hangs. `/debug` opens tools for debugging, reporting, and profiling. Architecture notes live in [packages/coding-agent/DEVELOPMENT.md](packages/coding-agent/DEVELOPMENT.md).

The first `bun dev` after a reboot can take several times longer than the usual ~2.5s: Bun and ~1400 source files get read cold from disk, and Windows Defender inspects each on its first touch of the boot session. If that bothers you during development, exclude the Bun process from real-time scanning (weigh it yourself; it trusts everything Bun runs):

```powershell
Add-MpPreference -ExclusionProcess 'bun.exe'
```

### Apple Silicon Nix builds

On Apple Silicon, `nix build .#oms` compiles the Apple Foundation Models bridge
with nixpkgs' Swift compiler and `apple-sdk_27`; host Xcode or Command Line Tools
are never used, and the build fails rather than shipping without the bridge.
Both are build-only dependencies. Using the models still requires macOS 27+, an
eligible device, and Apple Intelligence enabled. To build without the bridge, use
`oms.override { withAppleFm = false; }`.

## Monorepo

<details>
<summary><strong>Packages</strong></summary>

| Package | Description |
| --- | --- |
| [@oh-my-soup/pi-coding-agent](packages/coding-agent) | The CLI and SDK (primary package) |
| [@oh-my-soup/pi-ai](packages/ai) | Multi-provider LLM client with streaming |
| [@oh-my-soup/pi-catalog](packages/catalog) | Model catalog, provider descriptors, identity, KDL policy rules |
| [@oh-my-soup/pi-agent-core](packages/agent) | Agent runtime: tool calling, state |
| [@oh-my-soup/pi-tui](packages/tui) | Terminal UI library with differential rendering |
| [@oh-my-soup/pi-natives](packages/natives) | N-API bindings for grep, shell, text, highlight, VCS |
| [@oh-my-soup/pi-utils](packages/utils) | Shared utilities: logger, streams, dirs |
| [@oh-my-soup/omstype](packages/omstype) | ArkType-compatible schema validation |
| [@oh-my-soup/oms-stats](packages/stats) | Local usage dashboard (`oms stats`) |
| [@oh-my-soup/pi-mnemopi](packages/mnemopi) | Local SQLite memory engine |
| [@oh-my-soup/snapcompact](packages/snapcompact) | Bitmap-frame context compression |
| [@oh-my-soup/browser-relay](packages/browser-relay) | Chrome extension for driving your own tabs |
| [@oh-my-soup/tool-views](packages/tool-views) | Shared React tool-call renderers for HTML session exports |
| [@oh-my-soup/pi-wire](packages/wire) | Collab protocol types and relay constants |
| [@oh-my-soup/pi-metaharness](packages/metaharness) | Benchmark runners and dashboard |
| [@oh-my-soup/typescript-edit-benchmark](packages/typescript-edit-benchmark) | Edit benchmark suite |

Outside `packages/`: [`sdk/`](sdk) holds the Go, Python, and Rust RPC clients, and [`python/roboms`](python/roboms) is a self-hosted GitHub issue-triage bot that runs `oms --mode rpc` in per-issue worktrees.

</details>

<details>
<summary><strong>Rust crates</strong></summary>

| Crate | Description |
| --- | --- |
| [oms-natives](crates/natives) | The N-API `cdylib`; aggregates the crates below |
| [oms-shell](crates/shell) | Embedded bash 5.3 engine (parser, VM, process spawning, sessions), PTY, and process management |
| [oms-builtins](crates/builtins) | In-process command-line utilities plus process builtins (ps, top, pgrep, pkill, …) |
| [oms-vfs](crates/vfs) | Virtual filesystem facade for the embedded shell and coreutils |
| [oms-xfs](crates/xfs) | Parallel ignore-aware walker, directory-listing cache, glob, and content search for natives and shell |
| [oms-ast](crates/ast) | tree-sitter summaries and ast-grep rewrites, 50+ grammars |
| [oms-edit](crates/edit) | Edit engine behind the `edit` tool: hashline/patch modes, streaming previews, atomic apply, fuzz harness |
| [oms-diff](crates/diff) | jsdiff-compatible Myers diff and structured-patch primitives |
| [oms-vcs](crates/vcs) | In-process Git and Jujutsu via gitoxide and jj-lib |
| [oms-iso](crates/iso) | Worktree isolation: APFS clones, reflinks, overlayfs, projfs |
| [oms-predict](crates/predict) | Prompt-composer word prediction (n-gram, optional SmolLM2, macOS spell checker) |
| [oms-voice](crates/voice) | Audio capture, Opus, WebRTC |
| [oms-web](crates/web) | HTML selection, plain-text/Markdown rendering, and a sans-I/O web reader |
| [oms-vulkan](crates/vulkan) | Synchronous Vulkan 1.1 compute for the bundled Slang programs (Windows and Linux) |
| [vendor/](crates/vendor) | Vendored forks including `napi`, `grep-searcher`, and `tree-sitter-go` |

</details>

Platforms for the native addon: `linux-x64`, `linux-arm64`, `darwin-x64`, `darwin-arm64`, `win32-x64`, `win32-arm64`.

---


## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Oh My Soup is licensed under the [MIT License](LICENSE).

Third-party and vendored code, including the third-party portions identified
in `crates/builtins/LICENSE`, remains under its respective upstream license.
Each shipped component carries its own `THIRD-PARTY-NOTICES.txt`: the CLI
(`packages/coding-agent`), the native addon (`packages/natives`), and roboms
(`python/roboms`). `oms --license` prints the CLI's and the addon's.

© 2025 Mario Zechner<br>
© 2025-2026 Can Bölük<br>
© 2026 [Stencil Labs, Inc.](https://stencil.so)<br>
© 2026 Oh My Soup

## Acknowledgments

oms grew out of [Oh My Pi](https://github.com/can1357/oh-my-pi) by [@can1357](https://github.com/can1357), which is built on [Pi](https://github.com/badlogic/pi-mono) by [@mariozechner](https://github.com/mariozechner). Their work is the foundation this project stands on.

_made for terminals that stay open_

- [Oh My Soup](https://github.com/Oh-My-Soup/oh-my-soup)
- [Oh My Pi](https://github.com/can1357/oh-my-pi)
- [Changelog](https://github.com/Oh-My-Soup/oh-my-soup/blob/main/packages/coding-agent/CHANGELOG.md)
- [Releases](https://github.com/Oh-My-Soup/oh-my-soup/releases)
- [Discord](https://discord.gg/Q8CnpEgmgz)
- [MIT](https://github.com/Oh-My-Soup/oh-my-soup/blob/main/LICENSE)
