Refresh a file or search after edits without repeating source still in view.

`{"path":"src/main.ts"}` → current `[path#TAG]`, changed or unseen rows, deletions by old line number. Unchanged? Reuse visible rows with the current header.
`{"path":"src/main.ts","pattern":"load|save","fresh":true}` → expand matching windows even if already visible.

Use `read path:N-M` for exact ranges or capped output. NEVER edit from deletion notices or gaps.
