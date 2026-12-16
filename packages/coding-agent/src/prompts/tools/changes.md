Inspect uncommitted work at the Git repository root before handoff. Read-only; compares HEAD to disk, not the staged snapshot.

- `{}` → all session agents’ edited files, including unattributed hunks in those files.
- `{"scope":"workspace","group":"agent","include":["conflicts"]}` → include files with no recorded edits. A shared hunk need not be an overwrite; `overlap` means one actor changed another’s lines. Timing alone never proves ownership.
- `{"include":["symbols","verification"]}` → `+` added, `~` changed, `-` removed declarations and the prior verification result. A current input match does not prove test coverage.

Treat unrecorded work as potentially the user’s. `Partial` means some paths or rows are missing.
