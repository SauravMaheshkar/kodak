Reproduces some kernel benchmarks from [CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs](https://arxiv.org/abs/2605.19269) (Fig. 8, GEMM + SwiGLU) on a Modal H100, using [`coda-kernels`](https://github.com/open-lm-engine/coda-kernels) `v0.3.1`, and builds a fused MoE expert MLP from the same stack.

```bash
uv run benchmarks/bench_dense.py                # M=N=K in {4096, 8192}
uv run benchmarks/bench_dense.py --sizes 4096
uv run benchmarks/bench_moe.py                  # the MoE kernels below
uv run kodak-test                               # GPU tests, pytest args pass through (--log-cli-level=INFO shows each error)
```

 Everything is pinned in [`src/harness.py`](../src/harness.py): torch 2.10.0, nvidia-cutlass-dsl 4.9.0, coda-kernels v0.3.1 by commit (`dbfbbfb`, which pins quack to `HanGuo97/quack@341803c`, 0.6.5+fork.1), SonicMoE `371fcce`, and an H100 SXM.

## Results

NVIDIA H100 80GB HBM3, torch 2.10.0+cu128, CuTeDSL 4.9.0. The table is one run. Three fresh-container runs put CODA at 1.008x, 1.031x and 1.020x the best torch at 4096, and 1.042x, 1.038x and 1.023x at 8192.

| M=N=K | impl | ms | TFLOP/s | vs best torch | rel err |
|---|---|---|---|---|---|
| 4096 | bare cuBLAS GEMM (no epilogue) | 0.1924 ± 0.0017 | 714.2 | 1.063x | - |
| 4096 | best torch (split, default) | 0.2045 ± 0.0010 | 672.1 | 1.000x | 4.7e-3 |
| 4096 | **CODA** | 0.2028 ± 0.0015 | 677.5 | **1.008x** | 2.9e-3 |
| 8192 | bare cuBLAS GEMM (no epilogue) | 1.6189 ± 0.0027 | 679.2 | 1.029x | - |
| 8192 | best torch (interleaved, max-autotune) | 1.6652 ± 0.0291 | 660.3 | 1.000x | 6.4e-3 |
| 8192 | **CODA** | 1.5987 ± 0.0152 | 687.8 | **1.042x** | 2.6e-3 |

The paper reports these as a bar chart without exact values. Fig. 8's GEMM + SwiGLU axis tops out at 1.10x. Against torch's interleaved layout alone, as in an earlier version of this benchmark, CODA ran at 1.05x at 4096; most of that margin was the layout. So the claim is a small, consistent edge: 1.01-1.03x at 4096 and 1.02-1.04x at 8192. At 8192 the fused kernel matched or beat the epilogue-free cuBLAS GEMM in all three runs, so the SwiGLU is effectively free; at 4096 it costs 3-4%.


## MoE expert MLP

[`src/moe.py`](../src/moe.py) is a fused expert MLP for Qwen3-30B-A3B and gpt-oss-120b, assembled from existing pieces: quack's grouped (varlen) GEMM and its MoE backward epilogue `make_dgated_moe_mod` (quack also ships the gpt-oss variant, `dswiglu_oai_moe_mod`, and the clamped `swiglu_oai`), plus CODA's RMSNorm fold, `rstd_swiglu_scaled_preact_epi`.

[SonicMoE](https://arxiv.org/abs/2512.14080) ([code](https://github.com/Dao-AILab/sonic-moe)), from the same group and built on the same quack kernels, already fuses the MoE MLP: a grouped up-projection with the token gather, bias and activation (SwiGLU, GeGLU, ReGLU, ReLU, ReLU²) in one kernel, and a backward GEMM whose epilogue computes dSwiGLU and the routing-score gradient. **On Qwen3-30B-A3B, where both run the same math, SonicMoE's forward + backward is 1.13-1.14x faster than this project, and its up-projection is 1-2% faster** (tables below).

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

NVIDIA H100 80GB HBM3, 8192 tokens, uniform random top-k routing (skewed routing is only tested, not benchmarked), median of 30 interleaved runs. The tables are one run; the reproducibility table below has the speedups from every run. Error is the worst max-abs error over max-abs reference over every output, gradients included. SonicMoE gets the conservative setup: its input is RMSNorm-scaled outside the timing and its routing metadata is precomputed, as kodak's is; its error covers the output, routing-weight and weight gradients (it has no `rstd` input).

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

**Reproducibility.** Speedups move between fresh containers by more than the spread within a run, so these are the claims:

| speedup | run 1 | run 2 | run 3 | run 4 | claim |
|---|---|---|---|---|---|
| kodak vs best torch, Qwen3 up | 1.17x | 1.28x | 1.27x | 1.27x | 1.17-1.28x |
| kodak vs best torch, gpt-oss up | 1.19x | 1.20x | 1.17x | 1.20x | 1.17-1.20x |
| kodak vs best torch, Qwen3 forward + backward | 1.16x | 1.20x | 1.21x | 1.21x | 1.16-1.21x |
| kodak vs best torch, gpt-oss forward + backward | 1.11x | 1.04x | 1.07x | 1.06x | 1.04-1.11x |
| SonicMoE vs kodak, Qwen3 forward + backward | - | 1.13x | 1.14x | 1.14x | 1.13-1.14x |
| SonicMoE vs kodak, Qwen3 up | - | 1.01x | 1.02x | 1.02x | 1.01-1.02x |

Errors move between runs too, since the backward's reductions are not deterministic: kodak's stay within 5.2e-3 to 6.2e-3, SonicMoE's forward + backward ran 7.4e-3 to 9.2e-3, and torch's gpt-oss forward + backward 3.7e-2 to 4.4e-2. Max-autotune never helped torch's forward + backward: it ran 5-65% slower than the default compile there.

**Mainloop vs fusion.** On pre-gathered rows with no epilogue, quack's grouped GEMM ties `torch._grouped_mm` on Qwen3 (0.996-1.016x over three runs; 0.862 vs 0.874 ms in run 2) and is 1.06-1.09x faster on gpt-oss (2.477 vs 2.660 ms in run 2). So almost all of Qwen3's up-projection gain is the fusion, and on gpt-oss a third to a half of the 1.17-1.20x is the mainloop. MoE GEMMs are narrow (K = 2048 and 2880, fine-grained experts), so the epilogue's memory traffic is a larger share of the work than in the dense case.

**Gather placement.** quack's grouped GEMM, bare and with its own activation epilogue, with the gather in torch (TMA loads, gather timed) against the gather in the kernel (`A_idx`, cp.async loads). In ms from run 2, with the kernel gather's speedup over the torch gather in runs 2, 3 and 4:

| model | bare, torch gather | bare, kernel gather | activation, torch gather | activation, kernel gather |
|---|---|---|---|---|
| Qwen3-30B-A3B | 0.962 | **0.883** (1.09x, 1.10x, 1.10x) | 0.971 | **0.913** (1.06x, 1.07x, 1.08x) |
| gpt-oss-120b | **2.750** | 3.126 (0.88x, 0.90x, 0.91x) | **2.640** | 3.245 (0.81x, 0.94x, 0.94x) |

The kernel gather saves writing and re-reading the gathered rows, and wins where the GEMM is narrow (Qwen3's N = 1536). At gpt-oss's wider N = 5760, the cp.async mainloop's lower throughput costs more than the gather saves, by 6-19% depending on the run; the activation cell is the least stable number here. SonicMoE always gathers in the kernel, through this same `gemm_act`, so on gpt-oss-120b's shape its up-projection would likely give up 6-19% (inferred: SonicMoE cannot run gpt-oss's clamped activation, so this was not measured on SonicMoE itself). kodak always gathers in torch, so on Qwen3 it gives up 6-10%.

RMSNorm's gamma is folded into `w1` on both sides, which is exact for inference but means neither computes a gamma gradient.

### Known issues upstream

- quack's `packed_cd_b16x2` epilogue (C and D at twice GEMM-N, used by the backward) hangs the GPU at 256 × 192, whatever the cluster shape or scheduler, once the epilogue carries more than CODA's own. `bin/probe_tiles.py` shows it upstream: CODA's `dswiglu_preact_zdz_epi` passes every config, and the same epilogue plus a `RowVecReduce` hangs at all six 256 × 192 configs, dense and varlen alike, so varlen is not the trigger. kodak's backward hangs at 256 × 192 even without a row reduce (its epilogue also loads rstd and prob), and gpt-oss's, with clamps and two row reduces, at 256 × 160 too. `src/moe.py` prunes those tiles from the backward's autotuning.
- `coda.core` adds itself to quack's kernel-cache fingerprint on import, but quack's async compile workers compute the fingerprint before importing it. Their compiled kernels land in a directory the main process never reads, so every autotuned config compiles twice. The harness keeps quack's kernel cache on a Modal Volume, so only the first run pays.

## Credits

Compute for these experiments were made possible because of Modal Credits.
