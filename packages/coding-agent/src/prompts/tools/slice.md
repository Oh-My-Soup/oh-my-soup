Read a symbol in context before editing. Ambiguous name? Qualify it (`AgentSession.prompt`) or pin its defining file and line.

Use `inspect:true` to pair the declaration with type evidence and specific consumers before spending space on bodies. `structural` signatures come from source, not a type checker. `ranges` add exact lines; `callers` filters references, not dependencies.

```json
{"target":"SliceTool.execute","file":"packages/coding-agent/src/tools/insight/slice.ts","inspect":true,"ranges":["packages/coding-agent/src/tools/insight/slice.ts:25-32"],"callers":["packages/coding-agent/test/tools/slice.test.ts"]}
```

`[path#TAG]` + numbered lines are editable. Expand omissions with `read` using the printed `path:start-end`. Caller candidates are references, not proof of invocation; `inferred` matches need confirmation. Gaps mean coverage is incomplete.
