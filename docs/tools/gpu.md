# gpu

Run local float32 calculations without a model. Read `xd://gpu` for the schema and write a JSON object to that URL, or use `tool.gpu` in Eval. `gpu.enabled` defaults to `true` in Settings → Tools. The tool needs read permission.

```js
const result = JSON.parse(await tool.gpu({
  op: "matmul", rows: 2, inner: 3, cols: 2,
  a: [1, 2, 3, 4, 5, 6], b: [7, 8, 9, 10, 11, 12]
}));
print(result.device, result.values); // [58, 64, 139, 154]
```

Use `json.loads(await tool.gpu({...}))` in Python. Up to 64 values are returned as `{device, values}`. Larger results include `count`, a `preview` and an `artifact` field holding the `local://<N>.log` spill with the full JSON instead of `values`.

| Operation | Flat row-major inputs | Result |
| --- | --- | --- |
| `sum`, `mean`, `min`, `max` | `a` | One value |
| `add`, `sub`, `mul`, `div`, `dot` | Equal-length `a` and `b` | Elementwise values, or one value for `dot` |
| `distance`, `cosine` | Consecutive rows of `a` matching the width of `b` | Euclidean distance or cosine similarity per row; zero-norm cosine is zero |
| `matmul` | `a` shaped `rows` × `inner`, `b` shaped `inner` × `cols` | `rows` × `cols` |

Each array holds 1–1,048,576 values. Matrix products may use at most 268,435,456 multiply-accumulates. Nonfinite inputs, nonfinite outputs and division by zero are errors. CPU and GPU rounding and reduction order can differ.

## Residency

The interactive CLI starts a compute worker after first paint. It opens a Vulkan device, builds the kernels and retains its command queue and mapped buffers. It does not keep the GPU busy or load model weights. Headless callers start on demand. After `gpu.idleMinutes` (default 15) without work the worker exits; the next calculation can incur cold startup again. Native diff acceleration and model workers have separate lifetimes.

- `{"op":"status"}` reports `cold`, `vulkan` or `cpu` without starting the worker or renewing its idle timer.
- `{"op":"warm"}` initializes the backend or retries an unavailable device.
- Calculations default to `device: "auto"`: try Vulkan with the Slang SDK, otherwise use CPU. Set `SLANG_DIR` to the absolute SDK root outside the workspace or put `slangc` on the system PATH. `device: "cpu"` bypasses GPU initialization; `device: "vulkan"` requires hardware execution.

For approved custom elementwise functions see [gpu_kernel](gpu-kernel.md).
