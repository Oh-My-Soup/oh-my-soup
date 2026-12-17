Run affected tests and project checks for working-tree changes (including staged and untracked files). `plan:true` previews commands without executing; REQUIRED in plan mode.

- Scope by file or symbol: `{"target":"parseHeader","file":"src/parser.ts","plan":true}`. Multiple files: `{"paths":["src/parser.ts","src/header.ts"]}`.
- Ready to ship? `{"gate":true,"paths":["src/parser.ts"],"plan":true}` previews check-only formatting, lint, types and focused tests for JS/TS, Rust or Python. Omit `plan` to run. Missing gates block a baseline; `commands` cannot replace them in gate mode.
- Before editing: `{"target":"src/parser.ts","baseline":true}`. After editing repeat without `baseline`. Compares identical command plans against the visible baseline, otherwise the last visible matching run.
- `plan:true` shows matching historical evidence with its agent and time. `{"paths":["src/parser.ts"],"reuse":true}` accepts a prior pass for unchanged discovered inputs and checks; a miss runs checks. Gates, baselines and explicit commands always run unless planning.
- Missing coverage? `{"commands":["bun test ./test/parser.test.ts"]}` replaces discovery; ordinary bash approvals apply.
- Failure digest? Read its raw `local://<N>.log` link or expand a group via `digest` with `{"source":"local://7.log","mode":"expand","group":1}`.

NEVER report gaps, stale results or zero tests as passing.
NEVER cite historical evidence as a fresh run, gate or baseline.
