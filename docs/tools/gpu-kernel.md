# gpu_kernel

Enable **GPU Compute** and **Custom GPU Expressions** in Settings → Tools (`gpu.enabled: true`, `gpu.programmable: true`). Custom expressions are off by default.

**Require GPU Expression Approval** (`gpu.requireApproval`, default `true`) asks every time, even on CPU or in `yolo`. Without an approval interface, these calls fail closed. Turn it off to follow the usual `exec` permissions, including unattended execution when allowed. A `deny` policy always blocks the tool.

Read `xd://gpu_kernel` for the schema. For example, write this JSON to return the nonnegative part of each weighted difference:

```json
{"expression":"max(0, (x - y) * 0.5)","a":[1,7,9],"b":[2,3,1]}
```

The result values are `[0,2,4]`. Inputs and outputs use the [gpu](gpu.md) format. `x` and `y` are the current elements of `a` and `b`. Omit `b` for zero `y`, otherwise supply the same length as `a`. `i` is the zero-based index, `n` the array length.

- Decimal or scientific notation, parentheses, `+`, `-`, `*`, `/` and numeric conditionals such as `x > 0 ? sqrt(x) : 0`. Comparisons: `<`, `<=`, `>`, `>=`, `==`, `!=`.
- Functions: `abs`, `sqrt`, `sin`, `cos`, `tanh`, `exp`, `log`, `floor`, `ceil`, `pow`, `min`, `max`, `clamp`.
- Maximum 1,024 characters, depth 32 and 128 operations. No loops, arbitrary indexing, declarations, includes or raw shader modules.

A worker translates the parsed expression into a fixed Slang kernel and caches compiled pipelines while warm. A new expression needs compilation. `device: "auto"` can instead evaluate the same expression on CPU; `"vulkan"` forbids CPU fallback. Keep values in the domains of the functions used; this is float32 math, not symbolic or arbitrary-precision arithmetic.
