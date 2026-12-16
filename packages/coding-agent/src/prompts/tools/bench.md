Compare deterministic local programs before trusting a speedup. `mode:"compare"` checks outputs once per input; default `bench` rotates launch order and measures 7 samples after 1 warmup per variant/input. First variant = reference. Wall includes process startup; negative paired change = faster. A 95% interval spanning zero is inconclusive.

- `{"variants":[{"name":"A","argv":["node","-p","2**10"]},{"name":"B","argv":["node","-p","1<<10"]}]}`
- `{"mode":"compare","inputs":["0","10"],"seed":7,"variants":[{"name":"A","argv":["node","-p","Number(process.argv[1])+{seed}","{input}"]},{"name":"B","argv":["node","-p","+process.argv[1]+{seed}","{input}"]}]}`

`{input}` and `{seed}` substitute once inside arguments only (seed defaults to 0). No shell, redirection or stdin. Use repeatable programs: runs share the session directory and leave side effects. `files` lists workspace-relative outputs each run MUST rewrite. Exit, stdout, stderr and files must match byte-for-byte, including warmups. Nonzero exit, missing/stale files or >1 MiB per output invalidate comparison. Maximum 128 launches total.
