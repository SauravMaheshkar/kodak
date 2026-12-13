"""kodak's MoE expert MLP kernels vs torch on an H100.

up    the up-projection forward (gather, grouped GEMM, RMSNorm scale, bias,
      activation): the varlen analogue of the paper's GEMM-RMS-SwiGLU benchmark.
      A bare torch._grouped_mm on pre-gathered rows, with no epilogue, shows
      what the epilogue costs.
mlp   the whole routed expert MLP, forward and backward.

Usage:
    uv run benchmarks/bench_moe.py [--models qwen3-30b-a3b gpt-oss-120b]
        [--stages up mlp] [--tokens 8192]
"""

import argparse

import modal

from harness import Row, app, gpu_function, measure, report, torch_variants

MODELS = {
    "qwen3-30b-a3b": dict(dim=2048, ffn=768, experts=128, top_k=8, expert="swiglu"),
    "gpt-oss-120b": dict(dim=2880, ffn=2880, experts=128, top_k=4, expert="gpt_oss"),
}
STAGES = ("up", "mlp")


@gpu_function
def bench(models: list[str], stages: list[str], tokens: int) -> dict[str, list[Row]]:
    import torch

    import moe
    import reference
    from moe import Expert
    from reference import MoeInputs, MoeShape, moe_inputs

    def up(fn, i: MoeInputs, **kwargs):
        return fn(i.x, i.w1, i.rstd, i.routing, i.expert, i.b1, **kwargs)

    def mlp(fn, i: MoeInputs, **kwargs):
        return fn(*i.leaves()[:5], i.routing, i.expert, i.b1, i.b2, **kwargs)

    def with_grads(out, i: MoeInputs, dout):
        return (out, *torch.autograd.grad(out, i.leaves(), dout))

    results: dict[str, list[Row]] = {stage: [] for stage in stages}
    for name in models:
        spec = MODELS[name]
        shape = MoeShape(**{**spec, "expert": Expert(spec["expert"])})
        R = tokens * shape.top_k

        if "up" in stages:
            layouts = {"interleaved": moe_inputs(shape, tokens)}
            layouts["split"] = layouts["interleaved"].split()
            i = layouts["interleaved"]
            gathered = i.x[i.routing.A_idx]
            offs = i.routing.cu_seqlens_m[1:]
            impls = {
                "grouped_mm": lambda: torch._grouped_mm(gathered, i.w1.mT, offs=offs),
                "kodak": lambda: up(moe.moe_up, i),
            }
            references = {}
            for layout, li in layouts.items():
                split = layout == "split"
                variants = torch_variants(lambda li=li, split=split: up(reference.moe_up, li, split=split), layout)
                oracle = up(reference.moe_up, li.oracle(), split=split)
                impls |= variants
                references |= dict.fromkeys(variants, oracle)
            references["kodak"] = references["torch/interleaved/eager"]

            timings = measure(impls, references)
            results["up"].append(Row(name, 2 * R * 2 * shape.ffn * shape.dim, timings))
            del layouts, i, gathered, impls, references

        if "mlp" in stages:
            dout = torch.randn(tokens, shape.dim, device="cuda", dtype=torch.bfloat16)
            layouts = {"interleaved": moe_inputs(shape, tokens, requires_grad=True)}
            layouts["split"] = layouts["interleaved"].split()
            i = layouts["interleaved"]
            impls = {"kodak": lambda: with_grads(mlp(moe.moe_mlp, i), i, dout)}
            references = {}
            o = i.oracle()
            oracle = tuple(t.detach() for t in with_grads(mlp(reference.moe_mlp, o), o, dout.double()))
            del o
            # the split layout is the same math with w1 and b1 regrouped, so
            # its oracle is the interleaved one with their gradients regrouped
            # (a second fp64 oracle does not fit next to gpt-oss's first)
            oracles = {
                "interleaved": oracle,
                "split": tuple(
                    reference.split_layout(t, dim=1) if name in ("w1", "b1") else t
                    for name, t in zip(("out", "x", "rstd", "probs", "w1", "w2", "b1", "b2")[: len(oracle)], oracle, strict=True)
                ),
            }
            for layout, li in layouts.items():

                def forward(li=li, split=layout == "split"):
                    return mlp(reference.moe_mlp, li, split=split)

                variants = {
                    label: lambda f=f, li=li: with_grads(f(), li, dout)
                    for label, f in torch_variants(forward, layout).items()
                }
                impls |= variants
                references |= dict.fromkeys(variants, oracles[layout])
            references["kodak"] = oracle

            timings = measure(impls, references)
            # forward 2 GEMMs (2R*2F*K + 2R*F*K), backward twice that
            results["mlp"].append(Row(name, 3 * 6 * R * shape.ffn * shape.dim, timings))
            del layouts, i, impls, references, oracle, oracles

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--tokens", type=int, default=8192)
    args = parser.parse_args()
    with modal.enable_output(), app.run():
        results = bench.remote(args.models, args.stages, args.tokens)
    titles = {"up": "MoE up-projection, forward", "mlp": "MoE expert MLP, forward + backward"}
    for stage, rows in results.items():
        report(titles[stage], rows)
