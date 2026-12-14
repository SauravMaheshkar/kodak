Reproduces some kernel benchmarks from [CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs](https://arxiv.org/abs/2605.19269) (Fig. 8, GEMM + SwiGLU) on a Modal H100, using [`coda-kernels`](https://github.com/open-lm-engine/coda-kernels) `v0.3.1`, and builds a fused MoE expert MLP from the same stack.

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


## MoE expert MLP

[`src/moe.py`](../src/moe.py) is a fused expert MLP for Qwen3-30B-A3B and gpt-oss-120b, assembled from existing pieces: quack's grouped (varlen) GEMM and its MoE backward epilogue `make_dgated_moe_mod` (quack also ships the gpt-oss variant, `dswiglu_oai_moe_mod`, and the clamped `swiglu_oai`), plus CODA's RMSNorm fold, `rstd_swiglu_scaled_preact_epi`.

[SonicMoE](https://arxiv.org/abs/2512.14080) ([code](https://github.com/Dao-AILab/sonic-moe)), from the same group and built on the same quack kernels, already fuses the MoE MLP: a grouped up-projection with the token gather, bias and activation (SwiGLU, GeGLU, ReGLU, ReLU, ReLU²) in one kernel, and a backward GEMM whose epilogue computes dSwiGLU and the routing-score gradient. **On Qwen3-30B-A3B, where both run the same math, SonicMoE's forward + backward is 1.13x faster than this project, and the up-projections tie** (tables below).

Where this project differs from SonicMoE:

- gpt-oss's exact clamped SwiGLU, forward and backward; SonicMoE has no clamp, so it cannot run gpt-oss's expert math.
- RMSNorm's `rstd` is folded into the up-projection epilogue and into the backward; SonicMoE has no norm fusion. That saves one norm pass over the tokens, too small.
- The up-projection bias gradient is reduced in the backward epilogue (quack's mod does this); SonicMoE runs separate Triton kernels for both bias gradients.
- The routing weight is applied in the down-projection epilogue; SonicMoE applies it in its combine kernel.
- Tokens are gathered in torch, not in the kernel. SonicMoE always gathers in the kernel.
- kodak's backward runs its weight and input gradients as `torch._grouped_mm` on pre-gathered rows; SonicMoE runs them on quack with the gather inside.

### Kernels

- **Up-projection** (the paper's Kernel 6, RMSNorm + SwiGLU, on the varlen mainloop): one grouped GEMM applies the RMSNorm scale, the bias and the activation in its epilogue.
- **Down-projection:** grouped GEMM with the bias and routing weight in the epilogue.
- **Backward** (the paper's Kernel 10, SwiGLU backward, as quack's `make_dgated_moe_mod` plus the `rstd` scale): one grouped GEMM computes `dh = dout W2` and, in its epilogue, the activation gradient, the `rstd` scale, `p * h` for `dW2`, the routing-weight gradient and gpt-oss's up-projection bias gradient. Weight and input gradients are grouped GEMMs in torch, and the down-projection bias terms are two small fp32 GEMMs.

Both models run their exact expert math. Qwen3 uses SwiGLU without biases. gpt-oss uses its clamped SwiGLU (`gate * sigmoid(1.702 gate) * (up + 1)`, clamped at 7) with biases on both projections.

### Results

NVIDIA H100 80GB HBM3, 8192 tokens, uniform random top-k routing (skewed routing is only tested, not benchmarked), median of 30 interleaved runs, all from one run. Error is the worst max-abs error over max-abs reference over every output, gradients included. SonicMoE gets the conservative setup: its input is RMSNorm-scaled outside the timing and its routing metadata is precomputed, as kodak's is; its error covers the output, routing-weight and weight gradients (it has no `rstd` input).

**Up-projection, forward**

| model | experts × (dim → 2·ffn), top-k | best torch | **kodak** | SonicMoE | kodak vs best torch | rel err (kodak / SonicMoE / torch) |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 128 × (2048 → 1536), 8 | 1.183 ms (split, default) | **0.924 ms** | 0.915 ms | **1.28x** | 5.8e-3 / 6.0e-3 / 1.1e-2 |
| gpt-oss-120b | 128 × (2880 → 5760), 4 | 3.105 ms (split, default) | **2.595 ms** | - | **1.20x** | 6.2e-3 / - / 8.2e-3 |

**Expert MLP, forward + backward**

| model | best torch | **kodak** | SonicMoE | kodak vs best torch | SonicMoE vs kodak | rel err (kodak / SonicMoE / torch) |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 6.085 ms (split, default) | **5.050 ms** | 4.461 ms | **1.20x** | **1.13x** | 6.1e-3 / 9.2e-3 / 1.1e-2 |
| gpt-oss-120b | 15.124 ms (split, default) | **14.491 ms** | - | **1.04x** | - | 5.2e-3 / - / 3.8e-2 |

Speedups move between fresh containers by more than the spread within a run: the previous run measured the same four kodak-vs-torch speedups at 1.17x, 1.19x, 1.16x and 1.11x. Treat each as ±0.06. Max-autotune never helped torch's forward + backward: it ran 5-65% slower than the default compile there.

**Mainloop vs fusion.** On pre-gathered rows with no epilogue, quack's grouped GEMM is 1.01x faster than `torch._grouped_mm` on Qwen3 (0.862 vs 0.874 ms) and 1.07x on gpt-oss (2.477 vs 2.660 ms). So almost all of Qwen3's up-projection gain is the fusion, and on gpt-oss about a third of the 1.20x is the mainloop. MoE GEMMs are narrow (K = 2048 and 2880, fine-grained experts), so the epilogue's memory traffic is a larger share of the work than in the dense case.

**Gather placement.** quack's grouped GEMM, bare and with its own activation epilogue, with the gather in torch (TMA loads, gather timed) against the gather in the kernel (`A_idx`, cp.async loads), in ms:

| model | bare, torch gather | bare, kernel gather | activation, torch gather | activation, kernel gather |
|---|---|---|---|---|
| Qwen3-30B-A3B | 0.962 | **0.883** (1.09x) | 0.971 | **0.913** (1.06x) |
| gpt-oss-120b | **2.750** | 3.126 (0.88x) | **2.640** | 3.245 (0.81x) |

The kernel gather saves writing and re-reading the gathered rows, and wins where the GEMM is narrow (Qwen3's N = 1536). At gpt-oss's wider N = 5760, the cp.async mainloop's lower throughput costs more than the gather saves. SonicMoE always gathers in the kernel, through this same `gemm_act`, so on gpt-oss-120b's shape its up-projection would likely give up roughly 20%; kodak always gathers in torch, so on Qwen3 it gives up 6%.

RMSNorm's gamma is folded into `w1` on both sides, which is exact for inference but means neither computes a gamma gradient.

### Known issues upstream

- quack's `packed_cd_b16x2` epilogue (C and D at twice GEMM-N, used by the backward) hangs the GPU at 256 × 192, whatever the cluster shape or scheduler, once the epilogue carries more than CODA's own. `bin/probe_tiles.py` shows it upstream: CODA's `dswiglu_preact_zdz_epi` passes every config, and the same epilogue plus a `RowVecReduce` hangs at all six 256 × 192 configs, dense and varlen alike, so varlen is not the trigger. kodak's backward hangs at 256 × 192 even without a row reduce (its epilogue also loads rstd and prob), and gpt-oss's, with clamps and two row reduces, at 256 × 160 too. `src/moe.py` prunes those tiles from the backward's autotuning.
- `coda.core` adds itself to quack's kernel-cache fingerprint on import, but quack's async compile workers compute the fingerprint before importing it. Their compiled kernels land in a directory the main process never reads, so every autotuned config compiles twice. The harness keeps quack's kernel cache on a Modal Volume, so only the first run pays.

## Credits

Compute for these experiments were made possible because of Modal Credits.
