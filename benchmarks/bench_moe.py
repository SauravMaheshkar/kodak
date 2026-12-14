"""kodak's MoE expert MLP kernels vs torch on an H100.

up    the up-projection forward (gather, grouped GEMM, RMSNorm scale, bias,
      activation): the varlen analogue of the paper's RMSNorm + SwiGLU kernel.
      Baselines that answer three questions:
      - mainloop vs fusion: bare grouped GEMMs (no epilogue) on pre-gathered
        rows, torch._grouped_mm and quack's, show what the epilogue costs and
        how much of kodak's gain is quack's mainloop alone;
      - gather placement: quack's bare GEMM and its own activation epilogue
        (quack_act, no rstd), each with the gather in torch (TMA loads, gather
        timed) or in the kernel (A_idx, cp.async loads);
      - SonicMoE's up-projection (Qwen3 only: it has no gpt-oss
        clamp), which gathers in the kernel.
mlp   the whole routed expert MLP, forward and backward, with SonicMoE's
      (Qwen3 only).

SonicMoE gets the conservative setup: its input is RMSNorm-scaled outside the
timing (it has no norm fusion) and its routing metadata is precomputed, as
kodak's is. It returns no gradient for rstd and x is pre-normalized, so its
error covers the output, the routing weights and the weight gradients.

Usage:
    uv run benchmarks/bench_moe.py [--models qwen3-30b-a3b gpt-oss-120b]
        [--stages up mlp] [--tokens 8192]
"""

import argparse

import modal

from harness import Row, app, gpu_function, measure, report, stack, torch_variants

MODELS = {
    "qwen3-30b-a3b": dict(dim=2048, ffn=768, experts=128, top_k=8, expert="swiglu"),
    "gpt-oss-120b": dict(dim=2880, ffn=2880, experts=128, top_k=4, expert="gpt_oss"),
}
STAGES = ("up", "mlp")


@gpu_function
def bench(models: list[str], stages: list[str], tokens: int) -> tuple[str, dict[str, list[Row]]]:
    import torch
    from quack.gemm_interface import gemm, gemm_act
    from sonicmoe.enums import ActivationType
    from sonicmoe.functional import _DownProjection, _UpProjection
    from sonicmoe.functional.triton_kernels import TC_topk_router_metadata_triton

    import moe
    import reference
    from moe import Expert, Routing
    from reference import MoeInputs, MoeShape, moe_inputs

    QUACK_ACT = {Expert.swiglu: "swiglu", Expert.gpt_oss: "swiglu_oai"}

    def up(fn, i: MoeInputs, **kwargs):
        return fn(i.x, i.w1, i.rstd, i.routing, i.expert, i.b1, **kwargs)

    def mlp(fn, i: MoeInputs, **kwargs):
        return fn(*i.leaves()[:5], i.routing, i.expert, i.b1, i.b2, **kwargs)

    def with_grads(out, i: MoeInputs, dout):
        return (out, *torch.autograd.grad(out, i.leaves(), dout))

    class Sonic:
        """SonicMoE's expert MLP on kodak's inputs: same weights (zero-copy
        views in its (N, K, E) layout), same routing, RMSNorm applied ahead."""

        def __init__(self, i: MoeInputs, requires_grad: bool = False):
            T, top_k = i.probs.shape
            E = i.w1.shape[0]
            self.T, self.K, self.TK = T, top_k, T * top_k
            flat = torch.empty_like(i.routing.row_expert)
            flat[i.routing.order] = i.routing.row_expert
            meta = [torch.empty(n, dtype=torch.int32, device="cuda") for n in (E, E + 1, self.TK, self.TK, self.TK)]
            _, self.offs, self.gather, self.scatter, self.rscatter = meta
            TC_topk_router_metadata_triton(flat.view(T, top_k).to(torch.int32), E, *meta)

            def leaf(t):
                return t.detach().requires_grad_(requires_grad)

            self.x = leaf((i.x.float() * i.rstd[:, None]).to(i.x.dtype))
            self.scores = leaf(i.probs.float())
            self.w1 = leaf(i.w1.permute(1, 2, 0))
            self.w2 = leaf(i.w2.permute(1, 2, 0))

        def up(self):
            a, h = _UpProjection.apply(
                self.x, self.w1, None, self.offs, self.TK, self.K, self.gather, self.scatter, self.rscatter,
                None, False, ActivationType.SWIGLU, False, False,
            )  # fmt: skip
            return h, a

        def mlp(self):
            h, a = self.up()
            return _DownProjection.apply(
                a, h, self.w2, None, self.scores, self.offs, self.T, self.K, self.gather, self.scatter,
                self.rscatter, None, False, ActivationType.SWIGLU,
            )  # fmt: skip

        def mlp_with_grads(self, dout):
            out = self.mlp()
            _, ds, dw1, dw2 = torch.autograd.grad(out, (self.x, self.scores, self.w1, self.w2), dout)
            return out, ds, dw1.permute(2, 0, 1), dw2.permute(2, 0, 1)

    def quack_up(i: MoeInputs, routing: Routing, act: bool, kernel_gather: bool):
        """quack's grouped GEMM, bare or with its own activation epilogue (no rstd)."""
        R, N = routing.A_idx.shape[0], i.w1.shape[1]
        A, A_idx = (i.x, routing.A_idx) if kernel_gather else (i.x[routing.A_idx], None)
        if not act:
            return gemm(A, i.w1.mT, out=i.x.new_empty(R, N), cu_seqlens_m=routing.cu_seqlens_m, A_idx=A_idx)
        return gemm_act(
            A, i.w1.mT, bias=i.b1, activation=QUACK_ACT[i.expert], cu_seqlens_m=routing.cu_seqlens_m, A_idx=A_idx,
            preact_out=i.x.new_empty(R, N), postact_out=i.x.new_empty(R, N // 2),
        )  # fmt: skip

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
            out = i.x.new_empty(R, 2 * shape.ffn)
            impls = {
                "grouped_mm": lambda: torch._grouped_mm(gathered, i.w1.mT, offs=offs),
                "quack_gemm/pregathered": lambda: gemm(gathered, i.w1.mT, out=out, cu_seqlens_m=i.routing.cu_seqlens_m),
                **{
                    f"quack_{kind}/{where}_gather": lambda act=kind == "act", kg=where == "kernel": quack_up(
                        i, i.routing, act, kg
                    )
                    for kind in ("gemm", "act")
                    for where in ("torch", "kernel")
                },
                "kodak": lambda: up(moe.moe_up, i),
            }
            sonic = Sonic(i) if shape.expert == Expert.swiglu else None
            if sonic is not None:
                impls["sonicmoe"] = sonic.up
            references = {}
            for layout, li in layouts.items():
                split = layout == "split"
                variants = torch_variants(lambda li=li, split=split: up(reference.moe_up, li, split=split), layout)
                oracle = up(reference.moe_up, li.oracle(), split=split)
                impls |= variants
                references |= dict.fromkeys(variants, oracle)
            references["kodak"] = references["torch/interleaved/eager"]
            if sonic is not None:
                references["sonicmoe"] = references["kodak"]

            timings = measure(impls, references)
            results["up"].append(Row(name, 2 * R * 2 * shape.ffn * shape.dim, timings))
            del layouts, i, gathered, out, impls, references, sonic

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
            sonic = None
            if shape.expert == Expert.swiglu:
                sonic = Sonic(i, requires_grad=True)
                impls["sonicmoe"] = lambda: sonic.mlp_with_grads(dout)
                out, _, _, dprobs, dw1, dw2 = oracle
                references["sonicmoe"] = (out, dprobs, dw1, dw2)

            timings = measure(impls, references)
            # forward 2 GEMMs (2R*2F*K + 2R*F*K), backward twice that
            results["mlp"].append(Row(name, 3 * 6 * R * shape.ffn * shape.dim, timings))
            del layouts, i, impls, references, oracle, oracles, sonic

    return stack(), results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--tokens", type=int, default=8192)
    args = parser.parse_args()
    with modal.enable_output(), app.run():
        env, results = bench.remote(args.models, args.stages, args.tokens)
    print(env)
    titles = {"up": "MoE up-projection, forward", "mlp": "MoE expert MLP, forward + backward"}
    for stage, rows in results.items():
        report(titles[stage], rows)
