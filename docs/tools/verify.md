# verify

> Preview or run focused checks, then compare failures across edits.

Read `xd://verify` for the schema. Write one JSON object per call to `xd://verify` (discoverable, `exec` approval).

## Plan and run

```json
{"plan":true}
```

Without a scope, discovery starts from working-tree changes, including staged and untracked files. Outside a repository, supply a file, a symbol with its defining file, `paths`, or explicit commands. A symbol selects its containing file. Use `paths` instead of `target`/`file` for multiple roots.

```json
{"target":"parseHeader","file":"src/parser.ts","plan":true}
```

`plan:true` lists commands and working directories without running them. It is required in plan mode. Omit it to execute a freshly derived plan. Discovery follows indexed consumers up to eight edges and selects affected tests and project checks, not a fallback full suite. Review package scripts: a project check can itself be broad or write files.

## Gate edits

```json
{"paths":["src/parser.ts"],"gate":true,"plan":true}
```

Omit `plan` to run check-only formatting, lint, types and focused tests. JS/TS and Python use installed tools; Rust uses scoped offline Cargo commands. Gate discovery avoids arbitrary format/fix scripts. This is not a sandbox: runners, tests, plugins and build scripts can have side effects.

`MISSING GATES` means required checks are unavailable or selection is incomplete. Available checks can still run, but the run cannot establish a baseline. Fix missing runners or narrow the scope. Discovery caps plans at 8 commands (16 for gates), 32 file arguments and 2,048 characters per command.

For a known check missed by discovery, run separately:

```json
{"commands":["bun test ./test/parser.test.ts"],"timeout":60}
```

`commands` replaces discovery, runs from the workspace root and cannot accompany `gate:true`. Supply 1–8 nonempty commands. Every command goes through the session's enabled `bash` tool, with normal approvals and policy. The working directory must be in the workspace; this does not restrict what the command can access. `timeout` is positive seconds per command, defaulting to the bash timeout.

## Compare failures

Before editing, execute a baseline. After editing, repeat without `baseline`:

```json
{"target":"src/parser.ts","baseline":true}
```

```json
{"target":"src/parser.ts"}
```

- A complete failing run can record a baseline; failures still return an error. `baseline:true` cannot accompany `plan:true`.
- Matching requires the same session, workspace, gate setting and ordered check plan. Among the last 12 retained runs, the latest matching baseline takes precedence over the latest matching run. The report must still be visible and unpruned. Changed discovery or compaction can leave no match.
- `new`, `recurring` and `resolved` compare reported failures, not causes. Diagnostic matching ignores moving line numbers. Recurring failures still fail the run.
- `@revision` identifies indexed sources, not a Git commit or the execution environment. `STALE` means sources changed during execution. An incomplete revision, timeout, missing exit status, detected zero tests, unrecovered shortened output or clipped diagnostics makes the result unsuitable for comparison. Inspect any linked `artifact://` output and narrow the plan or stabilize inputs before rerunning.

Read `Gaps` even on successful commands. A baseline records comparable evidence, not complete coverage. Never count a preview, skipped check or undiscovered test as passing.
