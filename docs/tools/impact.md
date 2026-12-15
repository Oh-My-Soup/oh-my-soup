# impact

> Trace downstream consumers, likely affected tests and contract boundaries before changing a symbol or file.

Discoverable, read-only. Read `xd://impact` for the live schema, then `write` one JSON payload as `content` to that URI. Approval covers a workspace tree search. Use the same [target selection](slice.md#selecting-a-target-slice-and-impact) as `slice`.

```json
{"target":"SliceTool.execute","file":"packages/coding-agent/src/tools/insight/slice.ts","depth":1}
```

```json
{"target":"packages/coding-agent/src/tools/insight/graph.ts","depth":3,"budget":2400}
```

## Reading the evidence

`depth` counts reverse import hops from the defining file: 0 stays there, 1 adds direct importers, default 3 follows transitive consumers including re-exports. `←` names one predecessor on a shortest path, not every route.

- Symbol counts are distinct reference lines within this scope, not call counts. `ref lsp` marks semantic references. Without usable in-graph references, `ref inferred` marks structural candidates; aliases and dispatch can defeat matching. A file target shows import evidence instead of symbol usage.
- Consumers import a file, not necessarily the selected symbol. Test labels come from paths, not test execution. Public API/barrel, RPC, persistence, native and wire format tags are review hints from exports, paths or source text, not proof a contract changed.
- `Partial:` identifies missing evidence. Increase `depth` for deeper consumers; use [lsp](lsp.md) for references outside import scope. Increase `budget` for truncated output (default 1,200 tokens, maximum 8,192). Open cited lines with [read](read.md) or [slice](slice.md) before editing; snippets can be shortened and lack edit anchors.

## Workspace graph

`impact` and `slice` use a disk snapshot rooted at the session working directory. The graph covers JavaScript/TypeScript (including JSX/TSX), Python (including `.pyi`) and Rust. Static imports can miss computed paths, runtime registration, generated code and external consumers. Zero results do not rule out use.

The listing refreshes on each request. Changed sources are rescanned; additions, removals and manifest changes invalidate import resolution. Save editor changes first. When ACP manages reads, disk analysis is refused; use [context](context.md) for individual files.

The walk respects Git ignores, skips hidden paths, links and sensitive filenames, and excludes unreadable, binary or invalid UTF-8 inputs. Limits: 32 directory levels, 16,000 inputs, 192 MiB total, 2 MiB per source or manifest, 16 MiB per recognized lockfile (digest only), 300,000 import specifiers. A larger output budget cannot restore excluded files or unresolved edges.
