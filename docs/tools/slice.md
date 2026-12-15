# slice

> Read an editable declaration with its dependencies and likely callers. Use [impact](impact.md) instead to trace downstream files and tests.

Discoverable, read-only. Read `xd://slice` for the live schema, then `write` one JSON payload as `content` to that URI. Approval covers a workspace tree search, even with `file` set. See [shared graph scope and limits](impact.md#workspace-graph).

## Selecting a target (slice and impact)

```json
{"target":"SliceTool.execute","file":"packages/coding-agent/src/tools/insight/slice.ts","include":[]}
```

- A bare name can match members of different owners. Qualify with `Owner.member` or `Owner::member`. If still ambiguous, use the reported defining `file` and 1-based `line` inside the declaration, not a call site.
- A workspace-relative path selects the whole file. Add `line` to select the enclosing declaration instead. Without a declaration, caller evidence is limited to static import sites.

```json
{"target":"packages/coding-agent/src/tools/insight/slice.ts","line":254,"include":["types","constants"],"depth":2}
```

By default the target comes first, followed by related context. `include` defaults to `types`, `constants`, `dependencies` and `callers`; `[]` requests just the target in normal mode. `depth` counts dependency hops (default 1; 0 skips dependencies, not callers). Traversal stops at 256 visited declarations including the target.

## Inspect before expanding bodies

```json
{"target":"SliceTool.execute","inspect":true,"ranges":["packages/coding-agent/src/tools/insight/slice.ts:25-32"],"callers":["packages/coding-agent/test/tools/slice.test.ts"],"budget":1800}
```

`inspect:true` prioritizes the signature, requested ranges, related types and caller lines over the implementation body. A fitting `LSP hover` preview gives language-server information; `structural` means source syntax, not an inferred type. Long signatures may be abbreviated. Type locations marked `LSP` can supplement structural declarations.

- `ranges` and `callers` require inspect mode and graph files. Ranges are inclusive, 1-based `path:start-end`; overlapping lines print once.
- `callers` filters reference evidence only. Omit for all files, use `[]` to disable, or list files to check. Keep `callers` in `include` when filtering. `caller?` is a reference, not proof of invocation; confirm inferred matches with [lsp](lsp.md).

## Expanding and editing

`budget` defaults to 3,000 tokens, capped at 16,000 including labels, anchors and notices. Follow printed `read path:start-end` selectors individually with [read](read.md). Only `…`? Raise the budget. `gaps:` flags incomplete evidence, not just output truncation.

A dependency already fully [visible](context.md#visibility) can shrink to its signature and a selector. `fresh:true` repeats dependency bodies subject to the same budget. Only displayed numbered source rows under `[path#TAG]` authorize [edits](edit.md), never hover text, labels or omitted ranges.
