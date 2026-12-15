Share a TypeScript API across workers. `write` one self-contained module with explicit exports to `local://api.d.ts` (session-shared) or a workspace `.ts` file. Pass its path + revision, not copies.

`{"path":"local://api.d.ts","symbols":["parse"]}` reads signatures + referenced local types. Omit `symbols` for all exports. Pin `revision` from that read; STALE → reread before proceeding.

Add `"implementation":"src/parser.ts"` to check selected exports for strict assignability without running either module. Requires bash + installed tsrs outside plan mode. Incomplete ≠ compatible; use project checks for external dependencies.
