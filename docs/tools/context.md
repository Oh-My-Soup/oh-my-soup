# context

> Refresh one file after edits or repeat a search without paying for unchanged lines still in view.

Discoverable, read-only. Read `xd://context` for the live schema, then `write` one JSON payload as `content` to that URI. Approval is for the named file, not a tree search. Supply a local workspace path without selectors or a URI. When an editor manages reads, its buffer is authoritative; a denied read does not fall back to disk.

```json
{"path":"packages/coding-agent/src/tools/insight/slice.ts"}
```

The current `[path#TAG]` precedes changed or unseen numbered rows. Changes get space first; rows print in source order. With a retained comparison snapshot, notices identify the prior tag, final-newline changes and deleted **old** lines mapped to a current position or EOF. `…` separates discontinuous excerpts. Neither deletions nor gaps are editable source.

```json
{"path":"packages/coding-agent/src/tools/insight/slice.ts","pattern":"signatureEnd|params\\.inspect","fresh":true}
```

`pattern` is a nonempty, case-sensitive line regex. The first 100 matches select one neighboring line on each side. `Matches already visible.` means the search succeeded; `No matches.` means it found nothing. `fresh:true` bypasses visibility filtering and change comparison, not the pattern or size limits.

## Visibility

Only anchored source rows in successful, unpruned `read`, `grep`, `slice` or `context` results still in the active conversation count. Raw output, summary ranges and stored snapshots alone do not. After compaction, rows removed from view become eligible again; retained rows still count. No manual reset is needed.

When a snapshot is available, `context` can recognize unchanged rows shifted by insertions or deletions. Otherwise it compares visible text at the same line number. Reuse unchanged visible lines with the current header; if positions are uncertain, request `fresh:true` or a ranged [read](read.md) before [editing](edit.md).

## Limits

Use a regular text file up to 4 MiB and 20,000 newlines. Output is capped at 200 source rows or 16 KiB of numbered rows, not a configurable token budget. Follow the printed `read path:N-` selector for omitted lines, narrow the regex for excess matches, or use [grep](grep.md) for larger searches.
