Replay enabled `slice`, `impact`, `context`, `contract` reads and `verify` plans on disposable files. Use fixture-relative `/` paths only. No workspace or `local://` access, LSP or command execution. `verify` defaults to `plan:true`; specify a target or paths.

`{"files":{"a.ts":"first\nold\n"},"steps":[{"tool":"context","args":{"path":"a.ts"}},{"edit":"a.ts","content":"first\nnew\n"},{"tool":"context","args":{"path":"a.ts"},"expect":{"contains":"2:new","absent":"1:first","maxTokens":80}},{"compact":true},{"tool":"context","args":{"path":"a.ts"},"expect":{"contains":"1:first"}}]}`

`edit` replaces the whole file. `compact` prunes prior results; `reset` clears them. Both keep files. Assertions match literal substrings; errors fail unless `expect.error:true`. Inspect the `local://<N>.log` spill it names for raw responses. Limit: 48 initial files, 24 steps, 256 KiB JSON.
