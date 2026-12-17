# ida

> Open, edit, and script IDA Pro (idalib) databases hosted by the oms daemon and shared by every agent and oms process.

`ida` is a discoverable tool device (`xd://ida`). It drives the same daemon-hosted databases as the `dsm` eval namespace and `read` analysis views, with the backend fixed to IDA: it works whichever backend `disassembler.backend` selects for `read` and `dsm`.

## Source

- Entry: `packages/coding-agent/src/tools/ida.ts`
- Model-facing prompt: `packages/coding-agent/src/prompts/tools/ida.md`
- Key collaborators:
   - `packages/coding-agent/src/ida/settings.ts` — `ida.enabled`, `ida.python`, `ida.installDir` settings
   - `packages/coding-agent/src/ida/install.ts` — local install detection (`cfgIdaInstall`) and the tool gate (`cfgIdaAvailable`)
   - `packages/coding-agent/src/ida/runtime.ts` — Python interpreter discovery (must import `ida_domain` + `idapro`)
   - `packages/coding-agent/src/ida/worker.py` — idalib worker: views, edits, `exec` namespace and helpers
   - `packages/coding-agent/src/disasm/settings.ts` — `disassembler.maxOpen`, `disassembler.idleCloseSec` (shared by every backend)
   - `packages/coding-agent/src/disasm/backend.ts` — `DISASM_BACKENDS.ida`: store dir, `.i64`/`.idb` detection, worker script, SIGINT interrupts
   - `packages/coding-agent/src/disasm/store.ts` — executable sniffing, universal Mach-O slice selection, IDB location (`<agent dir>/idbs/<sha16>-<name>[.<arch>]/` or in place)
   - `packages/coding-agent/src/disasm/client.ts` — oms-side access: `acquireDatabase`, `findOpenDatabase`, `listDatabases`, `releaseDatabases`; request forwarding over daemon tunnels
   - `packages/coding-agent/src/daemon/modules/disasm.ts` — `disasm` daemon module: one unit per open database, IDB lock, LRU eviction, idle close
   - `packages/coding-agent/src/disasm/supervisor.ts` — `DisasmWorker`: the Python worker process, request queue, interrupts, idle autosave
   - `packages/coding-agent/src/tools/read-binary.ts` — `read` views on executables and `.i64`/`.idb` (when IDA is the active backend)
   - `packages/coding-agent/src/tools/tool-timeouts.ts` — `ida` exec timeout clamp

## Availability

- Exposed only when `ida.enabled` (default on) is set **and** a local IDA install shipping idalib is found. Gate: `cfgIdaAvailable` in `IdaTool.createIf` and the registry's tool gating. It does not depend on `disassembler.backend`: with `ghidra`, `binja` or `none` selected, `ida` still opens IDA databases while `read` views and `dsm` use (or lack) the selected backend.
- Install lookup: `ida.installDir` when set (authoritative; no fallback), else `$IDADIR`, `Paths.ida-install-dir` in `ida-config.json` (each path-delimited `$IDAUSR` entry, then `~/.idapro` or `%APPDATA%\Hex-Rays\IDA Pro`), else platform-specific standard locations. macOS checks `/Applications/IDA*/Contents/MacOS` and `~/Applications/IDA*/Contents/MacOS`; Linux checks `~/ida*` and `/opt/ida*`; Windows checks `%ProgramFiles%\IDA*`. The found directory is exported to workers as `IDADIR`. `ida.python` overrides the interpreter.
- `loadMode: "discoverable"` — mounted as `xd://ida` when xdev is on.
- Approval tiers: `list` → read, `exec` → exec, every other action → write.

### Settings

The open-database limit and idle close are daemon-wide and shared with the Ghidra and Binary Ninja backends, so the former `ida.maxOpen` and `ida.idleCloseSec` settings map onto `disassembler.maxOpen` (default 4) and `disassembler.idleCloseSec` (default 900, `0` = never). `ida.enabled` remains the tool's own switch.

## Inputs

| Field        | Type                                                                                                        | Required | Description                                                                                                                                                                              |
| ------------ | ----------------------------------------------------------------------------------------------------------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `action`     | `"list" \| "open" \| "save" \| "close" \| "exec" \| "rename" \| "comment" \| "set_type" \| "make_function"` | Yes      | Dispatch key.                                                                                                                                                                            |
| `db`         | `string`                                                                                                    | No       | Binary or `.i64`/`.idb` path (cwd-relative), an open DB id, or its unit key `ida:<id>`. `<bin>:@<arch>` picks a universal Mach-O slice. Optional when exactly one DB is open; required for `open`. |
| `target`     | `string`                                                                                                    | No       | Symbol name or `0x` address. `_`-prefixed Mach-O names also resolve without the underscore.                                                                                              |
| `name`       | `string`                                                                                                    | No       | New name for `rename`.                                                                                                                                                                   |
| `text`       | `string`                                                                                                    | No       | Comment text for `comment`.                                                                                                                                                              |
| `repeatable` | `boolean`                                                                                                   | No       | Repeatable comment (default `false`).                                                                                                                                                    |
| `decl`       | `string`                                                                                                    | No       | C declaration for `set_type`; a trailing `;` is added.                                                                                                                                   |
| `code`       | `string`                                                                                                    | No       | Python for `exec`.                                                                                                                                                                       |
| `save`       | `boolean`                                                                                                   | No       | `close`: save first (default `true`).                                                                                                                                                    |
| `timeout`    | `number`                                                                                                    | No       | `exec` seconds, default `120`; `clampTimeout("ida", …)` applies the positive `tools.maxTimeout` cap, then `1..3600`.                                                                     |

### Action-specific requirements

- `open`: `db`
- `rename`: `target`, `name`
- `comment`: `target`, `text`
- `set_type`: `target`, `decl`
- `make_function`: `target`
- `exec`: `code`
- `save` / `close`: the DB must already be open (they never open one).
- Structured edit actions and `save` use a fixed 120-second request timeout; `timeout` affects only `exec`.

## Outputs

- `list`: one line per open IDA database in the daemon — `id  module  format  arch/bitness  idbPath [<method> running]`, `id  (opening)  <ref>` while analyzing, or `No IDA databases open.`
- `open`: `Opened <id> (<module>, <format>, <arch> <bitness>-bit) → <idb>. read <source>:overview for the overview.`
- `save` / `close`: `Saved <idb>` / `Closed <id> (saved | discarded unsaved changes)`.
- Edits: one line, e.g. `Renamed 0x401000 sub_401000 → parse_header`.
- `exec`: captured stdout/stderr, then `=> <repr>` of the last expression, then the traceback on failure (`isError: true`); `(no output)` when all are absent. Text passes through `enforceInlineByteCap` (`50 KiB` default), retaining head/tail windows on overflow. Full output is saved as an artifact when artifact allocation/writing succeeds.
- `details`: `{ action, db?: <id>, meta?: OutputMeta }`. No custom renderer.

## Flow

1. `#resolveDb`: omitted `db` → the single open IDA DB; an open id or `ida:<id>` unit key → that DB; otherwise the path must be a file. Mutating actions and `exec` call `acquireDatabase(session, "ida", path, { arch })` (opens or creates); `save`/`close` look up `locateDatabase(DISASM_BACKENDS.ida, path).id` among open DBs.
2. Each DB is one global-scope `disasm` unit keyed `ida:<id>` in the oms daemon (`oms ps` lists, stops, and tails it), shared by every oms process. The unit holds the IDB lock and one long-lived Python worker (idalib allows one DB per process). `acquireDatabase` attaches to a running unit or asks the daemon to start one, then waits for the open; concurrent callers share one open, and aborting a caller only stops its wait. An open that outlasts 120 s fails with `IDA is still analyzing … Retry later`; the analysis continues in the unit.
3. Opening beyond `disassembler.maxOpen` databases (all backends) first saves and closes the least recently used unreferenced idle one.
4. Requests from every oms process are serialized per DB. The request timeout covers the queue wait: a request still queued at its deadline fails with `IDA <id> busy: <method> running for <n>s` without interrupting the running request.
5. Timeouts/aborts of a running request send SIGINT; the worker gets 5 s to respond, then it is killed. A caller abort targets only its own request.
6. `close` refuses while a `dsm` handle holds a reference to the DB; each `dsm` owner must close its own handle.

## `exec` namespace

Persistent per DB and shared by all agents (and by `dsm` handles on the same DB). Preloaded: `db` (ida_domain `Database`), `ida_domain`, the `ida_*` modules, `idautils`, and helpers (targets accept name, `0x` string, or int ea):

- `resolve`, `func`, `name_of`, `pseudocode`, `asm`
- `xrefs_to`, `xrefs_from`, `callers`, `callees`
- `functions(pattern)`, `strings(pattern)`, `imports(pattern)` — optional case-insensitive regex
- `hexdump(t, size=64)`, `read_bytes(t, size)`
- `rename`, `comment`, `set_type`, `make_function` — same implementations as the RPC actions
- `help_ida()` — one line per helper

## Side Effects

- Executables are copied into the IDB store dir; the original binary is never modified. `.i64`/`.idb` open in place.
- Universal (fat) Mach-O: only the selected slice is staged, so IDA analyzes a thin binary. Default slice is the first matching the host CPU (else the first); `:@<arch>` (lipo names, e.g. `x86_64`, `arm64e`; unnamed subtypes as `<family>.<subtype>`) picks another. Each slice gets its own store IDB.
- Changes persist on `save`, `close` (saves by default), idle autosave, idle close, LRU eviction, orderly `oms ps stop`, and oms process exit (each process flushes the DBs it attached to). The worker tracks mutations via IDB/Hex-Rays hooks and reports `dirty` on each response; a dirty DB autosaves ~10 s after its queue drains, and an `exec` since the last save counts as a possible edit. A new DB is saved by its first autosave.
- Units survive daemon restarts: the worker is re-adopted with its unsaved edits.
- DBs idle for `disassembler.idleCloseSec` (default 900, `0` = never) are saved and closed; reopening resets the `exec` namespace.
- DBs are not tied to session disposal; they outlive compaction and subagents.
- IDB store paths use the configured agent directory (`getAgentDir()`); `~/.oms/agent/idbs` is the ordinary default.

## Errors

- `No IDA database open; pass db=<binary path>` / `Multiple IDA databases open (…); pass db`
- `db not found: <ref>` / `<ref> is not open`
- `no <arch> slice; available: …` / `<path> is not a universal binary; drop :@<arch>`
- `<field> is required for <action>`
- An in-place IDB with an unpacked `.id0` sibling is refused as apparently open in IDA; close it there first.
- IDA unavailable (no interpreter imports `ida_domain` + `idapro`): install ida-domain or set `ida.python`.
- `IDA database <id> is in use by another process` — another process holds the IDB lock.
- `IDA <id> busy: …` — the queue ahead did not drain within the request timeout.
- `Database has <n> active dsm references; each owner must close its own handle` — `close` while `dsm` handles hold the DB.
- `IDA database ida:<id> closed; see \`oms ps logs <unit>\`` — the unit went away mid-request.
- `IDA <method> did not stop after interrupt; worker killed, changes since the last save are lost`.
