# changes

> Review uncommitted work, overlapping edits and prior verification before handoff.

Read `xd://changes` for the schema. Write one JSON object per call to `xd://changes` (discoverable, `read` approval). Run at the Git repository root. The comparison is **HEAD to disk**, not HEAD to index. `(staged)` flags a path; counts do not describe the staged snapshot.

## Choose scope

```json
{}
```

The default `session` scope groups by file. It includes files edited by any agent in the session journal and **all** remaining changes in those files, including possible user work. Without a journal, use `workspace` to see unattributed files too:

```json
{"scope":"workspace","group":"agent","include":["conflicts"]}
```

`workspace` includes unrecorded changes and untracked files. Restricted or unsupported paths can be skipped; look for `Partial`. Inspection is unavailable when ACP manages file reads. Use `include:[]` for counts and provenance only. `budget` defaults to 1,600 tokens, capped at 8,192.

## Interpret ownership

- `:line +added -removed` gives the worktree hunk start and counts per actor. `journal` lists recorded editors and tools, not ownership of every line. `timing only` is not attribution.
- Treat pre-existing changes, gaps between edits and unrecorded changes after edits as possible user work. Whole-file changes such as binary, oversized or mode-only changes lack line attribution.
- `shared hunk` means multiple actors contributed nearby changes. `overlap: A over B` means A changed lines from B. Separate hunks in the same file are not an overlap. These are review signals, not Git merge conflicts.

## Check symbols and evidence

```json
{"scope":"workspace","include":["symbols","verification"]}
```

Symbol and conflict rows describe the whole file, shown once even when grouped by agent. JS/TS, Python and Rust declarations are compared by qualified name and content, not line movement. `+` additions and `~` changes point into the worktree; `-` removals point into HEAD. Oversized or unparseable snapshots can omit symbols.

`Verification` reports the latest available [verify](verify.md) record, not a new run. Read freshness separately from pass/fail. `stale` means the indexed revision changed. `incomplete` flags a partial revision, skipped paths or changed files missing from the recorded inputs or current index, including deletions. `current` means the reported inputs match, not that tests exercised them.
