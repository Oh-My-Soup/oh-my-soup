Compute on flat, finite float32 arrays. Use `{"op":"status"}` to inspect the backend without starting it; `{"op":"warm"}` to initialize it. Both return JSON with `backend` (`cold`, `cpu`, `vulkan`) and optional `device` or `reason`.

- `sum`, `mean`, `min`, `max`: `a` only. Reductions and `dot` return one value.
- `add`, `sub`, `mul`, `div`, `dot`: equal-length `a`, `b`.
- `cosine`, `distance`: compare each consecutive row of `a` to vector `b`; row width = `b.length`. Zero-norm cosine → 0.
- `matmul` only: row-major `a[rows,inner]` × `b[inner,cols]` → `values[rows,cols]`; ≤268,435,456 multiply-adds.

```json
{"op":"cosine","a":[1,0,0,1],"b":[1,0]}
```
```json
{"op":"matmul","rows":2,"inner":2,"cols":1,"a":[1,2,3,4],"b":[5,6]}
```

Each array ≤1,048,576 values. Nonfinite results fail. JSON text: `{device,values}` or, above 64 values, `{device,count,preview,artifact}`. The `local://<N>.log` spill it names contains the complete `{device,values}`.

JS eval:
```js
const r = JSON.parse(await tool.gpu({op:"mul", a:[1,2], b:[3,4]}));
const values = r.values ?? JSON.parse(await read(r.artifact)).values;
```
