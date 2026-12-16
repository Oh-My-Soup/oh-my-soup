# survey

> Find where to start reading an unfamiliar subsystem.

Read `xd://survey` for the schema. Write one JSON object per call to `xd://survey` (discoverable, `read` approval).

```json
{"path":"packages/coding-agent/src/tools/insight"}
```

Use `{}` for the workspace or pass a workspace-relative source file or directory. Follow the numbered `Read` selectors with `read`. Use [impact](impact.md) for callers of a specific symbol.

## Read the map

- Arrows run from importer to dependency. `Internal` stays in scope; `Outgoing` leaves it; `Consumer` starts outside it. `External?` can be an unresolved workspace alias, not necessarily a third-party package.
- `Entry` favors conventional filenames, shebangs and modules imported by outside non-test code. `Hub` counts incoming and outgoing edges. `Public`, `State owner` and `Lifecycle` are declaration and naming clues, not runtime observations.
- `Test` includes in-scope tests and, for narrower scopes, outside tests up to three import hops away. The header counts only in-scope files and tests. No tests run.

## Interpret partial results

`path` filters the report, not the workspace scan. The static graph covers JS/TS, Python and Rust, respects Git ignores and excludes hidden paths. Dynamic use and unresolved imports can be absent. Disk analysis is unavailable when ACP manages file reads.

```json
{"path":"packages/coding-agent/src/tools/insight/verify.ts","budget":2400}
```

Narrow `path` for `Partial: symbols` (at most 24 ranked non-test files, subject to size limits). Raise `budget` for omitted output (default 1,200 tokens, cap 8,192). More output cannot recover skipped files, missing edges or examples beyond the 16-row limit per role.
