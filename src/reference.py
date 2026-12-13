"""Torch implementations of the kodak kernels.

In bf16 these are the baselines the benchmarks race (torch._grouped_mm, the
TorchTitan MoE path). With fp32 inputs they are the oracles the tests and
benchmarks check against: every op then runs in fp64, one expert at a time.

The gate and up columns of a gated projection come in two layouts: interleaved
(gate, up, gate, up, ...), as the kernels and gpt-oss's checkpoints take them,
or split (all gates, then all ups), as torch MLPs usually do.
"""

import itertools
from typing import NamedTuple

import torch

from moe import GPT_OSS_ALPHA, GPT_OSS_LIMIT, Expert, Routing, route

# elements per step of rel_err
CHUNK = 1 << 26


Tensors = torch.Tensor | tuple[torch.Tensor, ...]


def rel_err(out: Tensors, ref: Tensors) -> float:
    """Worst max-abs error over max-abs reference, across a tensor or a tuple of them."""
    if isinstance(out, torch.Tensor):
        out, ref = (out,), (ref,)

    def worst(o: torch.Tensor, r: torch.Tensor) -> float:
        assert o.shape == r.shape, (o.shape, r.shape)
        # chunked: whole fp64 copies of an expert weight gradient run to tens of GiB
        err = scale = 0.0
        for oc, rc in zip(o.flatten().split(CHUNK), r.flatten().split(CHUNK), strict=True):
            rc = rc.double()
            err = max(err, (oc.double() - rc).abs().max().item())
            scale = max(scale, rc.abs().max().item())
        return err / scale

    return max(worst(o, r) for o, r in zip(out, ref, strict=True))


def gate_up(z: torch.Tensor, split: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return z.chunk(2, dim=-1) if split else (z[..., 0::2], z[..., 1::2])


def split_layout(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Regroup interleaved gate/up entries along dim into the split layout."""
    return t.unflatten(dim, (-1, 2)).transpose(dim, dim + 1).flatten(dim, dim + 1).contiguous()


def gemm_swiglu(x: torch.Tensor, w: torch.Tensor, split: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense preact = x @ w^T and postact = silu(G) * U, as CODA's gemm_swiglu."""
    preact = x @ w.mT
    gate, up = gate_up(preact, split)
    return preact, torch.nn.functional.silu(gate) * up


def _clamp(t: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    # torch.where, not clamp: the gradient is zero where the clamp saturates,
    # equality included, as in quack's dswiglu_oai and torch.clamp from 2.14
    # (2.10's clamp lets it through at equality)
    return torch.where(t >= hi, hi, torch.where(t <= lo, lo, t))


def activation(z: torch.Tensor, expert: Expert, split: bool = False) -> torch.Tensor:
    gate, up = gate_up(z, split)
    if expert == Expert.swiglu:
        return torch.nn.functional.silu(gate) * up
    # gpt-oss: github.com/openai/gpt-oss, gpt_oss/torch/model.py, swiglu()
    gate = _clamp(gate, -float("inf"), GPT_OSS_LIMIT)
    up = _clamp(up, -GPT_OSS_LIMIT, GPT_OSS_LIMIT)
    return gate * torch.sigmoid(GPT_OSS_ALPHA * gate) * (up + 1)


def grouped_linear(rows: torch.Tensor, w: torch.Tensor, routing: Routing) -> torch.Tensor:
    """Row r times w[expert of r]^T: (R, K) x (E, N, K) -> (R, N)."""
    if rows.dtype == torch.bfloat16:
        return torch._grouped_mm(rows, w.mT, offs=routing.cu_seqlens_m[1:])
    bounds = routing.cu_seqlens_m.tolist()
    return torch.cat(
        [rows[lo:hi].double() @ w[e].double().mT for e, (lo, hi) in enumerate(itertools.pairwise(bounds))]
    )


def _out_dtype(x: torch.Tensor) -> torch.dtype:
    # bf16 baselines round where the kernels do; oracles stay in fp64
    return x.dtype if x.dtype == torch.bfloat16 else torch.float64


def moe_up(
    x: torch.Tensor,
    w1: torch.Tensor,
    rstd: torch.Tensor,
    routing: Routing,
    expert: Expert,
    b1: torch.Tensor | None = None,
    split: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather, grouped GEMM, RMSNorm scale, bias, activation: moe.moe_up's math."""
    z = grouped_linear(x[routing.A_idx], w1, routing) * rstd[routing.A_idx, None]
    if b1 is not None:
        z = z + b1[routing.row_expert]
    # every implementation stores the preact in bf16 and differentiates the
    # activation at that stored value, so the oracle rounds it there too:
    # otherwise a preact just under the gpt-oss clamp's bound that rounds onto
    # it saturates in the backward of every bf16 implementation but not the oracle's
    z = z.to(torch.bfloat16).to(_out_dtype(x))
    return z, activation(z, expert, split)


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
    split: bool = False,
) -> torch.Tensor:
    """moe.moe_mlp's math: up, activation, down, bias, routing weight, combine."""
    _, h = moe_up(x, w1, rstd, routing, expert, b1, split)
    y = grouped_linear(h, w2, routing)
    if b2 is not None:
        y = y + b2[routing.row_expert]
    y = y * probs.flatten()[routing.order, None]
    return y[routing.inv].unflatten(0, (-1, routing.top_k)).sum(1).to(_out_dtype(x))


class MoeShape(NamedTuple):
    dim: int  # K
    ffn: int  # per-expert hidden size; the up-projection is 2 * ffn wide
    experts: int
    top_k: int
    expert: Expert


class MoeInputs(NamedTuple):
    x: torch.Tensor  # (T, dim) bf16
    rstd: torch.Tensor  # (T,) fp32
    probs: torch.Tensor  # (T, top_k) fp32, softmax over each token's chosen experts
    w1: torch.Tensor  # (E, 2 * ffn, dim) bf16
    w2: torch.Tensor  # (E, dim, ffn) bf16
    b1: torch.Tensor | None  # (E, 2 * ffn) bf16, gpt-oss only
    b2: torch.Tensor | None  # (E, dim) bf16, gpt-oss only
    routing: Routing
    expert: Expert

    def oracle(self) -> "MoeInputs":
        """Fresh fp32 copies of the leaves, so the reference functions run in fp64.

        fp32 rather than fp64 leaves keep the gpt-oss weights and their
        gradients in memory; the math itself still runs in fp64.
        """
        return self._replace(
            **{
                name: t.detach().float().requires_grad_(t.requires_grad)
                for name in ("x", "rstd", "probs", "w1", "w2", "b1", "b2")
                if (t := getattr(self, name)) is not None
            }
        )

    def split(self) -> "MoeInputs":
        """The same experts with w1 and b1 in the split gate/up layout, as fresh leaves."""
        return self._replace(
            **{
                name: split_layout(t.detach(), dim=1).requires_grad_(t.requires_grad)
                for name in ("w1", "b1")
                if (t := getattr(self, name)) is not None
            }
        )

    def leaves(self) -> tuple[torch.Tensor, ...]:
        """The tensors gradients flow to, in moe_mlp's argument order."""
        biases = () if self.b1 is None else (self.b1, self.b2)
        return (self.x, self.rstd, self.probs, self.w1, self.w2, *biases)


def moe_inputs(shape: MoeShape, tokens: int, requires_grad: bool = False) -> MoeInputs:
    """Random tokens, uniformly random top-k routing, weights scaled so outputs stay O(1)."""
    g = torch.Generator(device="cuda").manual_seed(0)

    def randn(*size: int, scale: float = 1.0, dtype=torch.bfloat16) -> torch.Tensor:
        return (torch.randn(*size, device="cuda", generator=g) * scale).to(dtype)

    scores = torch.randn(tokens, shape.experts, device="cuda", generator=g)
    top = scores.topk(shape.top_k, dim=-1)
    gpt_oss = shape.expert == Expert.gpt_oss
    inputs = MoeInputs(
        x=randn(tokens, shape.dim),
        rstd=0.5 + torch.rand(tokens, device="cuda", generator=g),
        probs=top.values.softmax(-1),
        w1=randn(shape.experts, 2 * shape.ffn, shape.dim, scale=shape.dim**-0.5),
        w2=randn(shape.experts, shape.dim, shape.ffn, scale=shape.ffn**-0.5),
        b1=randn(shape.experts, 2 * shape.ffn, scale=0.1) if gpt_oss else None,
        b2=randn(shape.experts, shape.dim, scale=0.1) if gpt_oss else None,
        routing=route(top.indices, shape.experts),
        expert=shape.expert,
    )
    if requires_grad:
        for t in inputs.leaves():
            t.requires_grad_(True)
    return inputs
