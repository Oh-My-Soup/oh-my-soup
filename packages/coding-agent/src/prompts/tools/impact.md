Before changing a symbol or file, trace its downstream consumers, affected tests and contract boundaries.

`{"target":"AgentSession.prompt","file":"src/session/agent-session.ts","depth":1}` → direct importers only. Omit `depth` to follow re-exports and transitive imports up to three hops. `←` names one shortest-path predecessor.

`ref lsp` identifies a semantic reference. Inferred matches and file-level consumers are candidates, not proof of symbol use. Check `Partial` gaps before concluding there are no callers.
