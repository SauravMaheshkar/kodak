Reproduces some kernel benchmarks from [CODA: GPU Kernels as GEMM-plus-Epilogue Programs](https://arxiv.org/abs/2605.19269) (Fig. 8, GEMM + SwiGLU) on a Modal H100, using [`coda-kernels`](https://github.com/open-lm-engine/coda-kernels) `v0.3.1` and implements some new ones.

```bash
uv run benchmarks/bench_dense.py                # M=N=K in {4096, 8192}
uv run benchmarks/bench_dense.py --sizes 4096
uv run benchmarks/bench_moe.py                  # the MoE kernels below
uv run kodak-test                               # GPU tests, pytest args pass through (--log-cli-level=INFO shows each error)
```

## Results

NVIDIA H100 80GB HBM3, torch 2.10.0+cu128, CuTeDSL 4.9.0.

| M=N=K | impl | ms | TFLOP/s | vs best torch | rel err |
|---|---|---|---|---|---|
| 4096 | bare cuBLAS GEMM (no epilogue) | 0.1924 ± 0.0017 | 714.2 | 1.063x | - |
| 4096 | best torch (split, default) | 0.2045 ± 0.0010 | 672.1 | 1.000x | 4.7e-3 |
| 4096 | **CODA** | 0.2028 ± 0.0015 | 677.5 | **1.008x** | 2.9e-3 |
| 8192 | bare cuBLAS GEMM (no epilogue) | 1.6189 ± 0.0027 | 679.2 | 1.029x | - |
| 8192 | best torch (interleaved, max-autotune) | 1.6652 ± 0.0291 | 660.3 | 1.000x | 6.4e-3 |
| 8192 | **CODA** | 1.5987 ± 0.0152 | 687.8 | **1.042x** | 2.6e-3 |

The paper reports these as a bar chart without exact values. Fig. 8's GEMM + SwiGLU axis tops out at 1.10x. Against torch's interleaved layout alone, as in an earlier version of this benchmark, CODA ran at 1.05x at 4096; most of that margin was the layout. At 8192 the fused kernel matches the epilogue-free GEMM, so the SwiGLU is effectively free.


## New kernels: MoE expert MLP

[`src/moe.py`](../src/moe.py) carries the paper's dense MLP kernels over to a mixture-of-experts layer, on quack's grouped (varlen) mainloop with tokens gathered into expert order in torch.

- **Up-projection** (Kernel 6, GEMM-RMS-SwiGLU): one grouped GEMM applies the RMSNorm scale, the bias and the activation in its epilogue. The Qwen3 kernel reuses CODA's `rstd_swiglu_scaled_preact_epi`.
- **Down-projection:** grouped GEMM with the bias and routing weight in the epilogue.
- **Backward** (Kernel 10's GEMM-dSwiGLU): one grouped GEMM computes `dh = dout W2` and, in its epilogue, the activation gradient, the `rstd` scale, `p * h` for `dW2`, the routing-weight gradient and gpt-oss's up-projection bias gradient (built on quack's `make_dgated_moe_mod`). Weight and input gradients are grouped GEMMs in torch, and the down-projection bias terms are two small fp32 GEMMs.

Both models run their exact expert math. Qwen3 uses SwiGLU without biases. gpt-oss uses its clamped SwiGLU (`gate * sigmoid(1.702 gate) * (up + 1)`, clamped at 7) with biases on both projections.

NVIDIA H100 80GB HBM3, 8192 tokens, uniform random top-k routing (skewed routing is only tested, not benchmarked), median of 30 interleaved runs. Error is the worst max-abs error over max-abs reference over every output, gradients included.

**Up-projection, forward**

| model | experts × (dim → 2·ffn), top-k | bare grouped_mm (no epilogue) | best torch | **kodak** | vs best torch | rel err (kodak / best torch) |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 128 × (2048 → 1536), 8 | 0.862 ms | 1.138 ms (split, default) | **0.971 ms** | **1.17x ± 0.05** | 5.8e-3 / 1.1e-2 |
| gpt-oss-120b | 128 × (2880 → 5760), 4 | 2.733 ms | 3.037 ms (interleaved, max-autotune) | **2.559 ms** | **1.19x ± 0.05** | 6.2e-3 / 8.2e-3 |

**Expert MLP, forward + backward**

| model | best torch | **kodak** | vs best torch | rel err (kodak / best torch) |
|---|---|---|---|---|
| Qwen3-30B-A3B | 6.027 ms (split, default) | **5.201 ms** | **1.16x ± 0.05** | 6.1e-3 / 9.8e-3 |
| gpt-oss-120b | 15.013 ms (split, default) | **13.579 ms** | **1.11x ± 0.05** | 5.5e-3 / 4.7e-2 |

The ±0.05 is run-to-run spread, not the spread within a run: on fresh containers the same kernel moves by up to ~7% (gpt-oss's up-projection has measured 2.45 to 2.64 ms). Max-autotune never helped torch's forward + backward: it ran 5-40% slower than the default compile there.

The up-projection gains beat the dense kernel's because an MoE layer's GEMMs are narrow (K = 2048 and 2880, fine-grained experts), so the epilogue's memory traffic is a larger share of the work, and the fusion also absorbs the gathered bias and the activation. On gpt-oss the fused kernel beats even the epilogue-free grouped GEMM, because quack's varlen mainloop outruns `torch._grouped_mm` at that shape. The full MLP gains less: the backward's three weight and input gradient GEMMs have no epilogue to fuse and are plain `torch._grouped_mm` on both sides.

RMSNorm's gamma is folded into `w1` on both sides, which is exact for inference but means neither computes a gamma gradient.

### Known issues upstream

- quack's `packed_cd_b16x2` epilogue (C and D at twice GEMM-N, used by the backward) hangs the GPU at 256 × 192, whatever the cluster shape or scheduler, once the epilogue carries more than CODA's own. `bin/probe_tiles.py` shows it upstream: CODA's `dswiglu_preact_zdz_epi` passes every config, and the same epilogue plus a `RowVecReduce` hangs at all six 256 × 192 configs, dense and varlen alike, so varlen is not the trigger. kodak's backward hangs at 256 × 192 even without a row reduce (its epilogue also loads rstd and prob), and gpt-oss's, with clamps and two row reduces, at 256 × 160 too. `src/moe.py` prunes those tiles from the backward's autotuning.
- `coda.core` adds itself to quack's kernel-cache fingerprint on import, but quack's async compile workers compute the fingerprint before importing it. Their compiled kernels land in a directory the main process never reads, so every autotuned config compiles twice. The harness keeps quack's kernel cache on a Modal Volume, so only the first run pays.

## Credits

Compute for these experiments were made possible because of Modal Credits.
