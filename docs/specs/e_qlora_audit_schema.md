# E-QLoRA Joint Bit-Width & Rank Audit Schema

Dual License: `MIT OR Apache-2.0` | `SEED = 42`

## 1. Separation of Concerns (Zero Math-Washing)
- **Offline Audit (pre-deployment):** Computes per-layer entanglement/sensitivity proxy $S_{2,\ell}$, quantization error bound $\|\Delta \mathbf{W}_\ell\|_F$, and Pareto allocation $(r_\ell, b_\ell)$ under a fixed VRAM budget (e.g., `12288 MiB`).
- **Runtime Measurement (isolated subprocess per config):** Records `peak_vram_mib`, `per_token_ms`, and `eval_loss` with `SEED = 42`. Never average metrics across different GPUs or batch sizes without explicit metadata.

## 2. Required Baselines
| Configuration | Rank Policy | Bit-Width Policy | Purpose |
| :--- | :--- | :--- | :--- |
| `lora_fp16_ref` | Fixed $r$ | FP16/BF16 | Quality & VRAM ceiling reference |
| `qlora_uniform_nf4` | Fixed $r$ | Uniform NF4 | Memory-constrained baseline |
| `qlora_uniform_int8` | Fixed $r$ | Uniform INT8/FP8 | Higher-precision uniform baseline |
| `elo_rank_only_nf4` | Adaptive $S_{2,\ell}$ | Uniform NF4 | Isolates rank allocation effect |
| `e_qlora_joint` | Adaptive $(S_{2,\ell}, \text{err}_\ell)$ | Mixed NF4 / FP8 | Joint Pareto evaluation |

## 3. Canonical Schema Artifact
Machine-readable template stored at `artifacts/e_qlora_bench_schema.json`.
