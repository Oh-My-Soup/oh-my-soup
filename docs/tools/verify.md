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

## Decide whether to reuse a pass

`@revision` fingerprints the workspace’s indexed sources, manifests and recognized lockfiles, not a Git commit or the entire execution environment. Even a change outside the selected paths can invalidate it.

`plan:true` can show the agent, time and outcome of the latest recorded verification if the revision and discovered selection match. This is advisory. A normal execution still runs the checks.

```json
{"paths":["src/parser.ts"],"reuse":true}
```

Only an explicit `reuse:true` can skip execution. It requires a matching pass recorded by this running tool host, not just a saved report. A miss runs the discovered checks. Gates, baseline requests and explicit commands never skip execution on the strength of history.

- Matching requires the same workspace and session artifact scope, ordered inputs and checks, gate setting, timeout and shell configuration. Checks must already be allowed by policy. Plans with gaps, more than 128 roots or a live client terminal are ineligible.
- `Reused by request; nothing ran` is historical evidence, not a fresh pass. Omit `reuse` after changes outside the index, such as an environment or installed toolchain change.
- [changes](changes.md) compares the recorded inputs to changed files. It does not establish that a particular check ran against every file.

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
- Matching requires the same session, agent, workspace, gate setting and ordered check plan. Among the last 12 retained runs, the latest matching baseline takes precedence over the latest matching run. The full comparison report must still be visible and unpruned. Compaction can remove it even if advisory history survives; history cannot restore a baseline.
- `new`, `recurring` and `resolved` compare reported failures, not causes. Diagnostic matching ignores moving line numbers. Recurring failures still fail the run.
- `STALE` means the indexed revision changed during execution. Changed selection or permissions, an incomplete revision, timeout, missing exit status, detected zero tests, unrecovered shortened output or clipped diagnostics can also prevent comparison. Stabilize inputs or narrow the plan before rerunning.

When Mnemopi [reward learning](../mnemosyne-memory-backend.md#reward-learning) is enabled, focused verification earns the strongest evidence. Recognized checks from explicit commands or multi-file and incomplete plans can also update estimates when matched to fresh edits. This does not make an incomplete plan a passing gate. Plans without execution, historical passes, baselines and unrecognized results earn no credit. Learning never changes verification or approval requirements.

## Inspect a failure without rerunning

Long failing output can include a grouped digest with a raw `artifact://` link. Diagnostics and comparisons use the original output, not the preview. Read the linked artifact directly or write to `xd://digest` with the returned artifact and group numbers:

```json
{"source":"artifact://7","mode":"expand","group":1}
```

Use the returned `offset` to continue through occurrences. A clipped digest preview alone does not invalidate the underlying report.

Read `Gaps` even on successful commands. A baseline records comparable evidence, not complete coverage. Never count a preview, skipped check or undiscovered test as passing.
