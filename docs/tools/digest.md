# digest

> Group saved output, compare runs and inspect original occurrences without rerunning a command.

Read `xd://digest` for the schema. Write one JSON object per call to `xd://digest` (discoverable, `read` approval).

## Choose a view

```json
{"source":"local://7.log"}
```

Use a bare session spill URL (`local://<N>.log`) from this session. Each input must be a completed UTF-8 text spill (≤8 MiB and ≤200,000 lines), without NULs or an artifact truncation marker. Paths, selectors, linked files and live streams are not inputs. For larger logs or retained fragments, use `read` with a range such as `local://7.log:raw:1-100`.

| `mode` | Result |
| --- | --- |
| `auto` (default) | Groups by record kind and normalized text, with diagnostics first, counts, sample lines and available statistics. With `compare`, selects `delta`. |
| `errors` | Recognized errors and warnings only. No matches does not establish success. |
| `patterns` | Shows normalized patterns alongside samples when they differ, even for single occurrences. |
| `stats` | Diagnostics plus numeric distributions by field and unit, or JSON/NDJSON field types and value frequencies. Units stay separate; sampled quantiles and omitted subtrees are labeled. |
| `delta` | Compares group counts against the required `compare` artifact. |
| `expand` | Pages through one group's original occurrences in source order. |

```json
{"source":"local://7.log","mode":"errors","budget":600}
```

`budget` limits the report in tokens (integer 64–16,000; default 1,200). Check omission notices: filtered groups also count as omitted. Raise the budget for more groups or statistics. Summaries can clip samples and collapse shared stack frames; use the reported `L` line number to read the original directly.

## Compare runs

```json
{"source":"local://7.log","compare":"local://3.log"}
```

Read counts from baseline **3** to current **7**. Groups are new, changed in count, resolved or unchanged. Matching uses normalized records, not exact lines or root causes. A resolved group is absent from the current capture, not proof of a fix. Only `auto` and `delta` accept `compare`.

## Expand a group

```json
{"source":"local://7.log","mode":"expand","group":2}
```

Copy the positive `#N` from the report, not its row number. IDs are local to each artifact: for `resolved baseline #2`, use `local://3.log` instead. Omit `compare` when expanding.

```json
{"source":"local://7.log","mode":"expand","group":2,"offset":4,"budget":2400}
```

Continue only when the page reports `next offset=4` (substitute the returned value). `offset` counts occurrences skipped, defaults to zero and must be below the group count. Only `expand` accepts `group` and `offset`. If a single occurrence is clipped, increase the budget at the same offset or read its raw line range; the next offset advances past it.

[Bash](bash.md#outputs) can return this view automatically for eligible model calls. Use its `[raw output: …]` link as `source` and its `[baseline: …]` link for resolved groups.