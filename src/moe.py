"""Mixture-of-experts expert MLP as CODA GEMM-plus-epilogue programs.

Rows are (token, expert) pairs sorted by expert;
rows cu_seqlens_m[e] : cu_seqlens_m[e + 1] use expert e.

Tokens are gathered into row order in torch, so the GEMMs keep TMA loads.
quack can gather inside the kernel, but on SM90 a gathered A loads through
cp.async: that wins at Qwen3-30B-A3B's narrow N (6-10%) and loses 6-19% at
gpt-oss-120b's wide N (bench_moe.py's gather rows), so the gather is a
per-shape choice that kodak does not make yet.
"""

from enum import StrEnum
from typing import NamedTuple

import torch
from coda.core.gemm.epilogues import rstd_swiglu_scaled_preact_epi
from coda.core.gemm.gemm_interface import (
    _kernel_op,
    epilogue_autotune,
    gated_prune_fn,
)
from quack.activation import dswiglu, dswiglu_oai, swiglu_oai
from quack.epilogue.frontend import EpiMod, gemm_epilogue
from quack.epilogue.math import pack, unpack
from quack.epilogue.ops import ColVecLoad, ColVecReduce, RowVecLoad, RowVecReduce
from quack.gemm_config import GemmConfig, cta_tile_shape_m


class Expert(StrEnum):
    # silu(gate) * up, no biases (Qwen3, DeepSeek-V3, Mixtral)
    swiglu = "swiglu"
    # gate * sigmoid(1.702 gate) * (up + 1) on clamped preacts, biases on both projections
    gpt_oss = "gpt_oss"


GPT_OSS_ALPHA = 1.702
GPT_OSS_LIMIT = 7.0


class Routing(NamedTuple):
    """Rows are (token, expert) pairs sorted by expert, R = tokens * top_k of them."""

    A_idx: torch.Tensor  # (R,) int32 token of each row
    cu_seqlens_m: torch.Tensor  # (E + 1,) int32 row offsets of each expert, from 0
    row_expert: torch.Tensor  # (R,) int64 expert of each row
    order: torch.Tensor  # (R,) int64 token-major slot t * top_k + j of each row
    inv: torch.Tensor  # (R,) int64 row of each token-major slot
    top_k: int


def route(experts: torch.Tensor, num_experts: int) -> Routing:
    """Sort the (T, top_k) expert choices of each token into expert-major rows."""
    _, top_k = experts.shape
    flat = experts.flatten()
    order = flat.argsort(stable=True)
    counts = torch.bincount(flat, minlength=num_experts)
    cu_seqlens_m = torch.zeros(num_experts + 1, dtype=torch.int32, device=experts.device)
    cu_seqlens_m[1:] = counts.cumsum(0)
    return Routing(
        A_idx=(order // top_k).to(torch.int32),
        cu_seqlens_m=cu_seqlens_m,
        row_expert=flat[order],
        order=order,
        inv=order.argsort(),
        top_k=top_k,
    )


# ---- epilogues: the swiglu up-projection reuses coda's rstd_swiglu_scaled_preact_epi


@gemm_epilogue(
    outputs=("postact",),
    ops={"rstd": ColVecLoad("rstd"), "bias": RowVecLoad("bias")},
    mode="acc_pair",
)
def rstd_bias_swiglu_oai_epi(acc, rstd, bias):
    z = acc * rstd + bias
    gate, up = unpack(z)
    return {"D": z, "postact": swiglu_oai(gate, up, alpha=GPT_OSS_ALPHA, limit=GPT_OSS_LIMIT)}


@gemm_epilogue(ops={"prob": ColVecLoad("prob")})
def prob_epi(acc, prob):
    return {"D": acc * prob}


@gemm_epilogue(ops={"prob": ColVecLoad("prob"), "bias": RowVecLoad("bias")})
def bias_prob_epi(acc, prob, bias):
    return {"D": (acc + bias) * prob}


def _dact_epi(dgate, bias: bool) -> EpiMod:
    """The backward epilogue: quack's make_dgated_moe_mod with the rstd scale.

    packed_cd_b16x2: the accumulator is dh, one per (gate, up) pair; C carries
    the saved preact pairs and D the (dgate, dup) pairs, both at twice GEMM-N.
    dprob = <dh, h> is a scaled reduce (one fma per element). With biases, the
    fc1 bias gradient (dz before the rstd scale) reduces per expert in fp32.
    """
    reduces = {"dprob": ColVecReduce("dprob", scaled=True)}
    if bias:
        reduces |= {"dbias_gate": RowVecReduce("dbias_gate"), "dbias_up": RowVecReduce("dbias_up")}

    @gemm_epilogue(
        outputs=("postact",),
        ops={"rstd": ColVecLoad("rstd"), "prob": ColVecLoad("prob")},
        reduces=reduces,
        mode="packed_cd_b16x2",
    )
    def epi(acc, c, rstd, prob):
        gate, up = unpack(c)
        dgate_, dup, h = dgate(gate, up, acc * prob)
        out = {"D": pack(dgate_ * rstd, dup * rstd), "postact": h * prob, "dprob": (h, acc)}
        if bias:
            out |= {"dbias_gate": dgate_, "dbias_up": dup}
        return out

    return epi


dswiglu_rstd_prob_epi = _dact_epi(dswiglu, bias=False)
dswiglu_oai_rstd_prob_epi = _dact_epi(
    lambda gate, up, dh: dswiglu_oai(gate, up, dh, alpha=GPT_OSS_ALPHA, limit=GPT_OSS_LIMIT), bias=True
)


# ---- autotuned launches, one per (stage, expert): the autotune cache is keyed
# by tensor shapes alone, so expert variants must not share a tuner


def _launch(
    mod: EpiMod,
    config: GemmConfig,
    *,
    A: torch.Tensor,
    B: torch.Tensor,
    D: torch.Tensor,
    epi_args: dict,
    cu_seqlens_m: torch.Tensor,
    C: torch.Tensor | None = None,
) -> None:
    # coda's epilogue_launch takes no varlen arguments, so launch the mod
    # directly; quack's config pruning reads cu_seqlens_m itself
    if config.is_dynamic_persistent:
        semaphore = torch.zeros(1, dtype=torch.int32, device=A.device)
    else:
        semaphore = None
    mod.gemm(
        A=A,
        B=B,
        D=D,
        C=C,
        epi_args=epi_args,
        tile_M=config.tile_m,
        tile_N=config.tile_n,
        tile_K=config.tile_k,
        cluster_M=config.cluster_m,
        cluster_N=config.cluster_n,
        pingpong=config.pingpong,
        is_dynamic_persistent=config.is_dynamic_persistent,
        max_swizzle_size=config.max_swizzle_size,
        tile_count_semaphore=semaphore,
        cu_seqlens_m=cu_seqlens_m,
    )


def _register(name: str, op, mutates_args: tuple[str, ...], prune_fn=None):
    """Autotune op and register it as the torch custom op kodak::name.

    quack's on-disk autotune cache files results under the function's name, so
    each op gets its own: otherwise the expert variants, which share shapes,
    would share results.
    """
    op.__name__ = op.__qualname__ = name
    return _kernel_op(name=f"kodak::{name}", mutates_args=mutates_args)(epilogue_autotune(prune_fn=prune_fn)(op))


def _up_op(name: str, mod: EpiMod):
    def op(
        A: torch.Tensor,
        B: torch.Tensor,
        D: torch.Tensor,
        postact: torch.Tensor,
        rstd: torch.Tensor,
        bias: torch.Tensor | None,
        cu_seqlens_m: torch.Tensor,
        config: GemmConfig,
    ) -> None:
        epi_args = {"rstd": rstd, "postact": postact}
        if bias is not None:
            epi_args["bias"] = bias
        _launch(mod, config, A=A, B=B, D=D, epi_args=epi_args, cu_seqlens_m=cu_seqlens_m)

    return _register(name, op, mutates_args=("D", "postact"), prune_fn=gated_prune_fn)


def _down_op(name: str, mod: EpiMod):
    def op(
        A: torch.Tensor,
        B: torch.Tensor,
        D: torch.Tensor,
        prob: torch.Tensor,
        bias: torch.Tensor | None,
        cu_seqlens_m: torch.Tensor,
        config: GemmConfig,
    ) -> None:
        epi_args = {"prob": prob}
        if bias is not None:
            epi_args["bias"] = bias
        _launch(mod, config, A=A, B=B, D=D, epi_args=epi_args, cu_seqlens_m=cu_seqlens_m)

    return _register(name, op, mutates_args=("D",))


# Tiles at which these packed_cd_b16x2 epilogues never finish, whatever the
# cluster shape or scheduler (H100, quack 0.6.5+fork.1): 256x192 always, and
# 256x160 too once gpt-oss's bias-gradient row reductions are on. Every other
# tile completes. bin/probe_tiles.py reproduces the 256x192 hang with CODA's
# own epilogue plus a RowVecReduce.
DACT_HANGING_TILES = {
    Expert.swiglu: frozenset({(256, 192)}),
    Expert.gpt_oss: frozenset({(256, 192), (256, 160)}),
}


def dact_prune_fn(expert: Expert):
    def keep(config: GemmConfig, named_args: dict) -> bool:
        return (config.tile_m, config.tile_n) not in DACT_HANGING_TILES[expert]

    return keep


def dact(
    mod: EpiMod,
    config: GemmConfig,
    *,
    A: torch.Tensor,
    B: torch.Tensor,
    D: torch.Tensor,
    C: torch.Tensor,
    postact: torch.Tensor,
    dprob: torch.Tensor,
    db1: torch.Tensor | None,
    rstd: torch.Tensor,
    prob: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
) -> None:
    """One backward launch at a given config"""
    # reduce partials are per tile, so their buffers depend on the config:
    # dprob one per (row, N tile), the bias gradients one per (M tile, column)
    (R,), F, E = A.shape[:1], B.shape[1], B.shape[0]
    tile_m = cta_tile_shape_m(config.tile_m, config.cluster_m, config.device_capacity, False)
    sinks = {
        name: torch.empty(
            sink.sink_alloc_shape((R,), F, tile_m, config.tile_n, num_seqs=E if sink.dim == 1 else None),
            dtype=torch.float32,
            device=A.device,
        )
        for name, sink in mod.sinks.items()
    }
    _launch(
        mod,
        config,
        A=A,
        B=B,
        D=D,
        C=C,
        epi_args={"rstd": rstd, "prob": prob, "postact": postact, **sinks},
        cu_seqlens_m=cu_seqlens_m,
    )
    torch.sum(sinks["dprob"], dim=-1, out=dprob)
    if db1 is not None:
        # per-expert folds, interleaved back into the (gate, up) column pairs
        gate, up = (
            mod.sinks[n].host_finalize_varlen(sinks[n], cu_seqlens_m, tile_m) for n in ("dbias_gate", "dbias_up")
        )
        db1.copy_(torch.stack((gate, up), dim=-1).flatten(-2))


def _dact_op(expert: Expert, mod: EpiMod):
    def op(
        A: torch.Tensor,
        B: torch.Tensor,
        D: torch.Tensor,
        C: torch.Tensor,
        postact: torch.Tensor,
        dprob: torch.Tensor,
        db1: torch.Tensor | None,
        rstd: torch.Tensor,
        prob: torch.Tensor,
        cu_seqlens_m: torch.Tensor,
        config: GemmConfig,
    ) -> None:
        dact(
            mod,
            config,
            A=A,
            B=B,
            D=D,
            C=C,
            postact=postact,
            dprob=dprob,
            db1=db1,
            rstd=rstd,
            prob=prob,
            cu_seqlens_m=cu_seqlens_m,
        )

    return _register(
        f"dact_{expert}", op, mutates_args=("D", "postact", "dprob", "db1"), prune_fn=dact_prune_fn(expert)
    )


_UP = {
    Expert.swiglu: _up_op("up_swiglu", rstd_swiglu_scaled_preact_epi),
    Expert.gpt_oss: _up_op("up_gpt_oss", rstd_bias_swiglu_oai_epi),
}
_DOWN = {
    Expert.swiglu: _down_op("down_swiglu", prob_epi),
    Expert.gpt_oss: _down_op("down_gpt_oss", bias_prob_epi),
}
DACT_EPI = {Expert.swiglu: dswiglu_rstd_prob_epi, Expert.gpt_oss: dswiglu_oai_rstd_prob_epi}
_DACT = {expert: _dact_op(expert, mod) for expert, mod in DACT_EPI.items()}


@torch.compile(fullgraph=True)
def _combine(rows: torch.Tensor, inv: torch.Tensor, top_k: int) -> torch.Tensor:
    # sum each token's top_k rows in fp32, gathering instead of scattering so
    # the sum is deterministic
    return rows[inv].unflatten(0, (-1, top_k)).sum(1, dtype=torch.float32).to(rows.dtype)


@torch.compile(fullgraph=True)
def _drstd(dx: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    return (dx.float() * x.float()).sum(-1) / rstd


def _check(expert: Expert, *biases: torch.Tensor | None) -> None:
    has_bias = expert == Expert.gpt_oss
    assert all((b is not None) == has_bias for b in biases), (
        f"{expert} experts {'need' if has_bias else 'take no'} biases"
    )


def moe_up(
    x: torch.Tensor,
    w1: torch.Tensor,
    rstd: torch.Tensor,
    routing: Routing,
    expert: Expert,
    b1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert up-projection of RMSNorm(x) with its activation, forward only.

    Args:
        x: (T, K) bf16 tokens before RMSNorm scaling (gamma folded into w1).
        w1: (E, N, K) gate/up weights, gate and up rows interleaved.
        rstd: (T,) fp32 RMSNorm reciprocal RMS of each token.
        b1: (E, N) gate/up biases (bf16 or fp32), gpt-oss experts only.

    Returns:
        preact (R, N), saved for backward, and postact (R, N / 2).
    """
    _, N, K = w1.shape
    (R,) = routing.A_idx.shape
    assert N % 2 == 0 and x.shape[1] == K
    assert rstd.shape == (x.shape[0],) and rstd.dtype == torch.float32
    _check(expert, b1)
    preact = x.new_empty(R, N)
    postact = x.new_empty(R, N // 2)
    _UP[expert](
        A=x[routing.A_idx],
        B=w1,
        D=preact,
        postact=postact,
        rstd=rstd[routing.A_idx],
        bias=b1,
        cu_seqlens_m=routing.cu_seqlens_m,
    )
    return preact, postact


class _MoeMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rstd, probs, w1, w2, b1, b2, routing: Routing, expert: Expert):
        prob = probs.flatten()[routing.order].float()
        preact, postact = moe_up(x, w1, rstd, routing, expert, b1)
        y = x.new_empty(postact.shape[0], w2.shape[1])
        _DOWN[expert](A=postact, B=w2, D=y, prob=prob, bias=b2, cu_seqlens_m=routing.cu_seqlens_m)
        ctx.save_for_backward(x, rstd, w1, w2, b2, preact, prob)
        ctx.routing, ctx.expert = routing, expert
        ctx.probs_dtype = probs.dtype
        ctx.bias_dtypes = None if b1 is None else (b1.dtype, b2.dtype)
        return _combine(y, routing.inv, routing.top_k)

    @staticmethod
    def backward(ctx, dout):
        x, rstd, w1, w2, b2, preact, prob = ctx.saved_tensors
        routing: Routing = ctx.routing
        R, N = preact.shape
        E = w1.shape[0]
        offs = routing.cu_seqlens_m[1:]
        dout_rows = dout[routing.A_idx]
        biased = ctx.bias_dtypes is not None

        da = torch.empty_like(preact)
        hp = preact.new_empty(R, N // 2)
        dprob = prob.new_empty(R)
        db1 = prob.new_empty(E, N) if biased else None
        _DACT[ctx.expert](
            A=dout_rows,
            B=w2.mT,
            D=da,
            C=preact,
            postact=hp,
            dprob=dprob,
            db1=db1,
            rstd=rstd[routing.A_idx],
            prob=prob,
            cu_seqlens_m=routing.cu_seqlens_m,
        )

        # the weight gradients reduce over each expert's rows: K-grouped GEMMs
        dw2 = torch._grouped_mm(dout_rows.mT, hp, offs=offs)
        dw1 = torch._grouped_mm(da.mT, x[routing.A_idx], offs=offs)
        dx = _combine(torch._grouped_mm(da, w1, offs=offs), routing.inv, routing.top_k)
        drstd = _drstd(dx, x, rstd)

        db2 = None
        if biased:
            # y = p * (h W2^T + b2): dp gains <dout_t, b2_e>, and db2_e sums
            # p * dout_t over expert e's tokens. Both are small fp32 GEMMs
            # against the (T, E) routing weights.
            dout32 = dout.float()
            dprob += (dout32 @ b2.float().mT)[routing.A_idx, routing.row_expert]
            weights = prob.new_zeros(x.shape[0], E)
            weights[routing.A_idx, routing.row_expert] = prob
            db1, db2 = db1.to(ctx.bias_dtypes[0]), (weights.mT @ dout32).to(ctx.bias_dtypes[1])
        dprobs = dprob[routing.inv].view(-1, routing.top_k).to(ctx.probs_dtype)
        return dx, drstd, dprobs, dw1, dw2, db1, db2, None, None


def moe_mlp(
    x: torch.Tensor,
    rstd: torch.Tensor,
    probs: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    routing: Routing,
    expert: Expert,
    b1: torch.Tensor | None = None,
    b2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed expert MLP of RMSNorm(x), differentiable in every tensor argument.

    Args:
        x: (T, K) bf16 tokens before RMSNorm scaling (gamma folded into w1).
        rstd: (T,) fp32 RMSNorm reciprocal RMS of each token.
        probs: (T, top_k) routing weight of each token's chosen experts.
        w1: (E, N, K) gate/up weights, gate and up rows interleaved.
        w2: (E, K, N / 2) down weights.
        b1, b2: (E, N) and (E, K) biases (bf16 or fp32), gpt-oss experts only.

    Returns:
        (T, K) sum over each token's experts of prob * expert(RMSNorm(x)).
    """
    _check(expert, b1, b2)
    return _MoeMLP.apply(x, rstd, probs, w1, w2, b1, b2, routing, expert)
