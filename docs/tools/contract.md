# contract

> Share one TypeScript API across workers, read selected declarations and check an implementation against them.

Read `xd://contract` for the schema. Write one JSON object per call to `xd://contract`. Reads use `read` approval; adding `implementation` requires `exec` approval and is unavailable in plan mode.

## Publish and pin

Use [write](write.md) to put a self-contained module at `local://api.d.ts`:

```ts
interface Header { name: string; value: string }
export declare function parse(line: string): Header;
export declare function format(header: Header): string;
```

Read only the API needed by the parser worker:

```json
{"path":"local://api.d.ts","symbols":["parse"]}
```

The response includes `parse`, its referenced local `Header` declaration and the contract revision. Omit `symbols` for all explicit exports. Select exported names, not private helper names. Prefer explicit local declarations over `export *`, re-exports or imported types; unresolved exports and dependencies can make the read incomplete. Narrow `symbols` if the response is clipped.

Pass the path, selected names and returned 24-character revision to workers, not copies of the declarations. Add that exact string as `revision` on subsequent reads and checks. The pin covers the entire contract text, not just selected exports, the implementation or its dependencies. `STALE` stops the call before selection or checking. Reread without `revision`, reconcile changes and share the new pin.

- `local://` requires session storage shared by the participants. Use a regular UTF-8 TypeScript file up to 1 MiB under the session-local root, without symlinks, query strings or fragments. File eligibility and folder restrictions apply.
- Alternatively, use an indexed workspace-relative `.ts`, `.mts`, `.cts` or `.tsx` path, including declaration files. No `..` components. The implementation must be a different indexed workspace TypeScript file, not a `local://` URL.

## Check selected exports

For `src/parser.ts` exporting `parse`, the unpinned call is:

```json
{"path":"local://api.d.ts","symbols":["parse"],"implementation":"src/parser.ts"}
```

Add the pin for a shared handoff. The check asks whether the implementation is assignable **to** the expected API under strict TypeScript rules. It checks selected values and type exports, not exact equality. Here `format` is not required. Neither module is executed; compatibility says nothing about runtime behavior.

Checks require enabled `bash`, installed `tsrs` and a temporary directory outside the workspace. The checker runs through the approved [verify](verify.md) command path with a 30-second timeout. It uses a temporary no-emit configuration, not the project's `tsconfig` or ambient package types. Whole modules and their resolvable static TypeScript dependencies are checked (128 modules maximum), so unrelated source errors can still prevent a verdict.

`Missing` or `Incompatible` identifies an export to fix. `Incomplete` is not compatibility: inspect unresolved dependencies, unsupported directives or dynamic imports, checker availability and shortened output. Use the project's own checks for dependencies or configuration the isolated check cannot represent.
