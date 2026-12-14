# Learnings

- Never materialize gathered activations
- In-kernel cp.async gather wins at narrow N, loses up to 19% at wide N.
- Use quack for every grouped GEMM; `torch._grouped_mm` is 1-7% slower and gathers outside the kernel.
- kodak's compiled gather-sum combine runs near 1 TB/s; SonicMoE's `token_gather_sum` is 3x faster.
