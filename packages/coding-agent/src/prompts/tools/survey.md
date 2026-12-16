Map an unfamiliar subsystem before choosing what to read. Follow `Read` selectors in order; use `impact` for callers of a specific symbol.

`{"path":"src/session"}` includes tests and direct consumers outside the directory. Arrows point from importer to dependency. `External?` may be an unresolved workspace alias. Roles and ownership are inferred, not runtime traces.

`Partial`? Narrow the path for symbol coverage; raise `budget` for omitted rows. Missing edges do not rule out dynamic use.
