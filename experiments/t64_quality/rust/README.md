# Tensor64 pipeline Rust pilots

This workspace contains opt-in kernels and adapters. The Python workflows remain the oracle and production entrypoints; no existing pipeline file is replaced. Dependencies are pinned in `Cargo.toml` and `Cargo.lock`.

`t64-pipeline-rust-v1 g2-pass-a` computes the frozen G2 pass-A signature, normalized-text XXH64, and source byte offsets. It takes the A/B arrays from the Python `RandomState(1996)` oracle rather than recreating NumPy's RNG. `g2_rust_pass_a_v1.py` converts the sidecars to the `.npz` format consumed by the unchanged G2 pass B/C code.

`t64-pipeline-rust-v1 features` is a line-oriented policy feature kernel. It emits the same feature fields as `policy_screen_pretrain_v1.features`; policy decisions remain in that Python oracle. Its persistent stdin/stdout interface lets one Python screen worker reuse one Rust process.

Build with `cargo build --release --locked --manifest-path experiments/t64_quality/rust/Cargo.toml`. Keep Cargo's target directory outside Git. The parity driver and Rust executable are test inputs; never point them at an active production output directory.
