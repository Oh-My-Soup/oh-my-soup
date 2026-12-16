Inspect installed binaries, versions and missing prerequisites without installing packages or changing settings. Restricted sessions skip version probes.

- `{"action":"inspect","toolchain":"cpp"}` — compiler, SDK and native build helpers.
- `{"action":"resolve","toolchain":"rust-msvc"}` — Windows native Rust build with CMake, Ninja, libclang and x64 NASM. For Rust alone use `rust`.
- Pass the returned `env://…` handle to bash or bench for that invocation only. Missing prerequisites? Report them; no handle is issued.
