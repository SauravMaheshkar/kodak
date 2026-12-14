"""CODA's fused GEMM+SwiGLU vs torch on an H100 (arXiv 2605.19269, Fig. 8).

preact = x @ W^T and postact = silu(G) * U over its gate/up column pairs.
Torch runs eager and compiled (default and max-autotune), with the gate/up
columns interleaved or split; speedups are against the fastest of those.
A bare cuBLAS GEMM, with no epilogue, is the
reference for what the epilogue costs. Square bf16 shapes.

Usage:
    uv run benchmarks/bench_dense.py [--sizes 4096 8192]
"""

import argparse

import modal

from harness import Row, app, gpu_function, measure, report, stack, torch_variants


@gpu_function
def bench(sizes: list[int]) -> tuple[str, list[Row]]:
    import torch
    from coda.core.gemm.functional import gemm_swiglu

    import reference

    rows = []
    for d in sizes:
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(d, d, device="cuda", dtype=torch.bfloat16, generator=g)
        # (N, K) like nn.Linear.weight, scaled so outputs stay O(1)
        w = torch.randn(d, d, device="cuda", dtype=torch.bfloat16, generator=g) / d**0.5
        w_split = reference.split_layout(w, dim=0)

        impls = {
            "cublas_gemm": lambda: x @ w.mT,
            "coda": lambda: gemm_swiglu(x, w.mT),
            **torch_variants(lambda: reference.gemm_swiglu(x, w), "interleaved"),
            **torch_variants(lambda: reference.gemm_swiglu(x, w_split, split=True), "split"),
        }
        oracle = reference.gemm_swiglu(x.double(), w.double())
        oracle_split = reference.gemm_swiglu(x.double(), w_split.double(), split=True)
        references = {
            name: oracle_split if "/split/" in name else oracle for name in impls if name != "cublas_gemm"
        }
        rows.append(Row(label=f"M=N=K={d}", flops=2 * d**3, timings=measure(impls, references)))
        del oracle, oracle_split, references
    return stack(), rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 8192], help="square M=N=K sizes")
    with modal.enable_output(), app.run():
        env, rows = bench.remote(parser.parse_args().sizes)
    print(env)
    report("GEMM + SwiGLU", rows)
