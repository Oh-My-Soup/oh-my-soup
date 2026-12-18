# probe

> Replay real device calls on disposable text files. Assert what each response includes, omits or costs in output tokens.

Read `xd://probe` for the schema. Write the whole replay as one JSON object to `xd://probe` (discoverable, `exec` approval, unavailable in plan mode).

## Replay a context change

```json
{
  "files": {"a.ts":"first\nold\n"},
  "steps": [
    {"tool":"context","args":{"path":"a.ts"},"expect":{"contains":"1:first"}},
    {"edit":"a.ts","content":"first\nnew\n"},
    {"tool":"context","args":{"path":"a.ts"},"expect":{"contains":"2:new","absent":"1:first","maxTokens":80}},
    {"compact":true},
    {"tool":"context","args":{"path":"a.ts"},"expect":{"contains":["1:first","2:new"]}}
  ]
}
```

Each replay starts with fresh files and message history. Calls use mounted device argument handling and real responses. `edit` creates or replaces a whole file. `compact` marks prior fixture results pruned; `reset` clears fixture history. Both preserve files. Neither changes the parent conversation.

`contains` and `absent` match literal, case-sensitive substrings (one string or up to 16 per list). All assertions must hold. Errors fail by default; `expect.error:true` requires an error. `maxTokens` is an inclusive ceiling on that step's response text, not a billing estimate.

## Allowed calls

Only enabled built-ins from the parent session are available. Use a bare name or `xd://` prefix:

- `slice`, `impact`, `context` — fixture reads, without LSP.
- [contract](contract.md) — `path` and optional `symbols` only; no pin or implementation check.
- [verify](verify.md) — offline plans only. `plan` defaults to `true`; supply a target, paths or explicit commands. No dirty-tree discovery, installed-runner inspection, baselines or execution.

```json
{
  "files":{"api.ts":"export type ID = string;\n"},
  "steps":[
    {"tool":"contract","args":{"path":"api.ts","symbols":["ID"]},"expect":{"contains":"type ID"}},
    {"tool":"verify","args":{"paths":["api.ts"]},"expect":{"contains":"Offline plan"}},
    {"tool":"verify","args":{"paths":["api.ts"],"plan":false},"expect":{"error":true,"contains":"plans only"}}
  ]
}
```

This is a restricted replay surface, not a general-purpose sandbox. No arbitrary tools, shell, workspace files or `local://` access. Use fixture-relative `/` paths up to 256 characters; avoid absolute paths, `.`/`..`, empty components, `.git`, links, device names, globs and selectors. Put line ranges in the device's `ranges` field where supported.

## Results and limits

Rows show step number, output tokens and status. A failed assertion marks the replay failed but allows later steps to run. Read the returned `local://<N>.log` spill for the input JSON and raw device response text; the first line can be replayed. The fixture directory is removed, **not** the transcript. Omit secrets. Session artifact storage is required.

Limits: 48 initial files, 1–24 steps, 256 KiB serialized input, 30 seconds. Crossing 4 MiB cumulative response text stops the replay with a failure; the oversized response is not recorded.
