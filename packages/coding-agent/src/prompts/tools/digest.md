Inspect saved output without rerunning the command. Use complete text artifacts from this session (≤8 MiB and ≤200,000 lines each); for ranges or larger logs use `read`.

- `{"source":"local://7.log"}` groups repeated records. Use `errors` for diagnostics, `patterns` for recurring output, `stats` for numeric or JSON distributions.
- `{"source":"local://7.log","compare":"local://3.log"}` shows changes from 3 to 7. Resolved groups belong to 3; expand all others on 7.
- `{"source":"local://7.log","mode":"expand","group":2}` shows original occurrences of #2. Continue with the returned `offset`, not a line number.
