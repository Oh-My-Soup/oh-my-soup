# bench

> Check local programs for identical output before comparing their speed.

Read `xd://bench` for the schema. Write one JSON object per call to `xd://bench` (discoverable, `exec` approval). Each expanded command needs authorization through the enabled built-in `bash` tool. Plan mode, read-only or client-managed sessions and configured shell prefixes are unsupported.

## Differential comparison

```json
{
  "mode":"compare",
  "inputs":["0","10","32"],
  "seed":7,
  "variants":[
    {"name":"reference","argv":["node","-p","Number(process.argv[1])+{seed}","{input}"]},
    {"name":"candidate","argv":["node","-p","+process.argv[1]+{seed}","{input}"]}
  ]
}
```

Use 2–6 uniquely named variants with fixed executables. Arguments receive literal `{input}` and `{seed}` substitutions; `seed` defaults to 0 and does not seed the program automatically. Supply 1–16 strings for `{input}`. Without `inputs`, each variant runs on a single case. No shell syntax, redirection or stdin. A missing executable stops the comparison before launch.

`compare` defaults to one sample per case and permits no warmups. Increase `samples` to check repeatability. For each input, the first launch of the first variant is the reference, including for later runs of that variant. Both modes require exit 0 and byte-identical stdout, stderr and requested files. Mismatches report the first differing byte per output for up to three runs. Even identical nonzero exits are inconclusive.

All launches share the workspace directory. Programs can change files and other state; nothing is rolled back. To compare generated output, add `"files":["result.bin"]` and have every launch rewrite it. Supply up to four workspace-relative regular files without links. Missing, stale or unstable snapshots invalidate the comparison. Each stream and each file is limited to 1 MiB per launch.

## Measure interleaved runs

After resolving `env://node` with [environment](environment.md), use it for both variants:

```json
{
  "environment":"env://node",
  "variants":[
    {"name":"power","argv":["node","-p","2**10"]},
    {"name":"shift","argv":["node","-p","1<<10"]}
  ]
}
```

Default `bench` mode rotates launch order each round. It checks warmup output but excludes warmups from timing summaries. Wall time includes process startup, so this example measures whole Node invocations, not individual arithmetic operations.

- Per variant: wall median, p95 and median absolute deviation as a percentage of the median. CPU time, peak RSS and I/O operation medians appear only where the runtime supplies usable counters.
- With matching outputs: paired percentage change against the first variant, using each round’s total wall time across inputs. Negative means faster. Fewer than six measured rounds give no 95% interval; an interval spanning zero is inconclusive.
- Budget: `variants × inputs × (warmups + samples)` cannot exceed 128 launches. Defaults are 1 warmup (0–5) and 7 samples (1–32) in `bench` mode. `timeout` covers the whole call, not each launch (default 60 seconds, 1–300 subject to session limits).
