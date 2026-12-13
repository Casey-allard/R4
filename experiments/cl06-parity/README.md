# Cl+(0,6) 64-frame group: Rust vs TypeScript bit-identity

Checked 13 Dec 2026 on R4 main `5a61ae6`. **Result: bit-identical.**

Both sides dump their five tables as one byte string, in this order:

| Table | Bytes | Rust | TypeScript |
|---|---|---|---|
| `perm` | 64×8 u8 | `Cl06Group::get().perm` | `getCl06Table().perm` |
| `sign` | 64×8 i8 | `.sign` | `.sign` |
| `compose` | 64×64 u8 | `.compose` | `.compose` |
| `inverse` | 64 u8 | `.inverse` | `.inverse` |
| `generators` | 16 u8 | `.generators` | `.generators` |

5,200 bytes each; sha256 `414b4ef2da024d93779e2bf31e2cc5d0f356e846efc48405fd52374dc439d51f` for both, and `cmp` reports no difference.

Related checks on the same commit:
- `cargo test -p uor-r4-core`: 27 passed, 0 failed, including `v9_cl06_group_is_exact_64_frame_non_abelian`.
- `node --import ./experiments/cl06-parity/ts-ext.mjs --test src/engine/uorLutWasmEngine.test.ts`: 4 passed, 0 failed, including the Cl+(0,6) group-axiom test. The hook only resolves the extensionless `./uorLutWasmEngine` import; plain `node --test` fails on that import with ERR_MODULE_NOT_FOUND before any test runs.

## Reproduce (from the repo root)

```bash
(cd experiments/cl06-parity/rs && cargo run -q --release -- /tmp/cl06-rust.bin)
```

```bash
(cd experiments/cl06-parity && node dump.ts /tmp/cl06-ts.bin)
```

```bash
cmp /tmp/cl06-rust.bin /tmp/cl06-ts.bin && shasum -a 256 /tmp/cl06-*.bin
```

Planted defect (run 13 Dec): byte 4 of the TS dump (`perm[0][3]`) was overwritten with 7; `cmp` then reported `differ: char 4, line 1` and exited 1. The clean pair, rebuilt from these repo paths, compared identical.
