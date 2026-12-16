# environment

> Find installed local tools and use their paths for one command or benchmark.

Read `xd://environment` for the schema. Write one JSON object per call to `xd://environment` (discoverable, `exec` approval, unavailable in plan mode).

## Inspect prerequisites

```json
{"action":"inspect","toolchain":"cpp"}
```

Both actions list host platform, detected paths, available versions and missing prerequisites. They can run version or help commands outside workspace roots. Restricted sessions skip version probes. A path without a version is not a missing tool. Rust versions reflect host defaults, not workspace overrides.

| Toolchain | Required locally |
| --- | --- |
| `node` | Node.js; Bun is optional. |
| `python` | `python3` or `python`. Use the reported executable name. |
| `rust` | `rustc` and `cargo`. |
| `cpp` | `c++`, `g++` or `clang++`; on Windows, Visual Studio C++ Build Tools, Windows SDK headers and libraries, `cl`, `link` and `rc`. |
| `rust-msvc` | Windows only: `rust` and Windows `cpp` requirements, `libclang.dll`, CMake, Ninja and, on x64, NASM. Sets the CMake generator to Ninja. |

## Resolve and use a handle

```json
{"action":"resolve","toolchain":"node"}
```

`inspect` reports `Missing:` without failing. `resolve` fails without issuing a handle if prerequisites are missing. Neither action installs tools or changes settings. Correct the host installation or search path before resolving again.

On success, `resolve` returns a handle and the names of the variables it overrides. Pass the handle as `environment` to `bash`:

```json
{"command":"node --version","environment":"env://node"}
```

Or pass it to [bench](bench.md) for all variants in one call. The built-in `environment` tool must remain enabled. Each call resolves the handle against the current host, not a saved environment or pinned version. The overrides do not change the persistent shell. For `bash`, use a local non-interactive command without `name`, `pty`, SSH or an ACP client terminal.
