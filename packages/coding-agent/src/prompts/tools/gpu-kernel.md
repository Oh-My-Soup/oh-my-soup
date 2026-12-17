Map a custom float32 expression over `a` when `gpu` lacks the operation. Per-call approval by default, including CPU calls. Expressions only: no raw shaders, statements, indexing, or file access.

- `x` = `a[i]`; `y` = `b[i]` or 0. If supplied, `b` MUST match `a` in length. `i` = zero-based index; `n` = length.
- Decimal/scientific literals, parentheses, unary `+ -`, binary `+ - * /`. Comparisons `== != < <= > >=` only as ternary conditions (`x > 0 ? x : -x`).
- One argument: `abs sqrt sin cos tanh exp log floor ceil`; two: `pow min max`; three: `clamp(value,low,high)`.
- ≤32 nesting levels, ≤128 operations. Each array ≤1,048,576 finite float32 values. Nonfinite results fail.

```json
{"expression":"clamp(x * 2 + y, 0, 1)","a":[0.25,0.75],"b":[0.1,0.5]}
```

JSON text: `{device,values}` or, above 64 values, `{device,count,preview,artifact}`. The `local://<N>.log` spill it names contains the complete `{device,values}`.

```js
const r = JSON.parse(await tool.gpu_kernel({expression:"x > 0 ? sqrt(x) : 0", a:[-1,4]}));
const values = r.values ?? JSON.parse(await read(r.artifact)).values;
```
