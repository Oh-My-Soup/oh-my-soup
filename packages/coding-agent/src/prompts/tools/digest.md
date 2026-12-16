Inspect saved output without rerunning the command. Use complete text artifacts from this session (≤8 MiB and ≤200,000 lines each); for ranges or larger logs use `read`.

- `{"source":"artifact://7"}` groups repeated records. Use `errors` for diagnostics, `patterns` for recurring output, `stats` for numeric or JSON distributions.
- `{"source":"artifact://7","compare":"artifact://3"}` shows changes from 3 to 7. Resolved groups belong to 3; expand all others on 7.
- `{"source":"artifact://7","mode":"expand","group":2}` shows original occurrences of #2. Continue with the returned `offset`, not a line number.
