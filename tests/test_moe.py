import logging
from collections.abc import Callable

import pytest
import torch

import reference
from moe import GPT_OSS_LIMIT, Expert, moe_mlp, moe_up, route
from reference import MoeInputs, MoeShape, moe_inputs, rel_err

log = logging.getLogger(__name__)
# Every output and gradient is bf16, so error against the fp64 oracle bottoms
# out near one bf16 epsilon (2^-7) of the largest value: the worst measured is
# 0.95 eps forward and 0.85 eps for gradients. Anything past 1.5 eps is a bug.
TOL = 1.5 * torch.finfo(torch.bfloat16).eps
# the gpt-oss clamp's bounds and their bf16 neighbours
CLAMP_BOUNDS = (-7.03125, -7.0, -6.96875, 6.96875, 7.0, 7.03125)
GRAD_NAMES = ("x", "rstd", "probs", "w1", "w2", "b1", "b2")


def up_error(inputs: MoeInputs) -> float:
    o = inputs.oracle()
    out = moe_up(inputs.x, inputs.w1, inputs.rstd, inputs.routing, inputs.expert, inputs.b1)
    err = rel_err(out, reference.moe_up(o.x, o.w1, o.rstd, o.routing, o.expert, o.b1))
    log.info("error %.1e", err)
    return err


def mlp_errors(inputs: MoeInputs) -> dict[str, float]:
    """Errors of moe_mlp's output and of every gradient, for a random cotangent."""
    o = inputs.oracle()
    g = torch.Generator(device="cuda").manual_seed(2)
    dout = torch.randn(*inputs.x.shape, device="cuda", generator=g).to(inputs.x.dtype)
    out = moe_mlp(*inputs.leaves()[:5], inputs.routing, inputs.expert, inputs.b1, inputs.b2)
    ref = reference.moe_mlp(*o.leaves()[:5], o.routing, o.expert, o.b1, o.b2)
    grads = torch.autograd.grad(out, inputs.leaves(), dout)
    ref_grads = torch.autograd.grad(ref, o.leaves(), dout.double())
    names = GRAD_NAMES[: len(grads)]  # swiglu has no biases
    for name, grad, leaf in zip(names, grads, inputs.leaves(), strict=True):
        assert grad.dtype == leaf.dtype, name
    errors = {"out": rel_err(out, ref)}
    errors |= {name: rel_err(g, r) for name, g, r in zip(names, grads, ref_grads, strict=True)}
    log.info("errors %s", {name: f"{err:.1e}" for name, err in errors.items()})
    return errors


def assert_mlp_matches(errors: dict[str, float]) -> None:
    assert errors.pop("out") < TOL
    for name, err in errors.items():
        assert err < TOL, name


def test_route_sorts_rows_by_expert() -> None:
    experts = torch.tensor([[2, 0], [0, 1], [2, 1]], device="cuda")
    routing = route(experts, num_experts=4)

    assert routing.cu_seqlens_m.tolist() == [0, 2, 4, 6, 6]
    assert routing.row_expert.tolist() == [0, 0, 1, 1, 2, 2]
    # rows of one expert keep token order (stable sort)
    assert routing.A_idx.tolist() == [0, 1, 1, 2, 0, 2]
    assert torch.equal(experts.flatten()[routing.order], routing.row_expert)
    assert torch.equal(routing.order[routing.inv], torch.arange(6, device="cuda"))


def test_moe_up_matches_oracle(make_inputs: Callable[..., MoeInputs], routing: str) -> None:
    inputs = make_inputs()
    if routing == "skewed":
        assert inputs.routing.cu_seqlens_m[1] == 0  # expert 0 really is empty
    assert up_error(inputs) < TOL


def test_moe_mlp_matches_oracle(make_inputs: Callable[..., MoeInputs]) -> None:
    assert_mlp_matches(mlp_errors(make_inputs(requires_grad=True)))


@pytest.mark.parametrize("tokens", [1, 7])
@pytest.mark.parametrize("routing", ["uniform"])
def test_moe_mlp_handles_tiny_batches(make_inputs: Callable[..., MoeInputs]) -> None:
    # one token over 8 experts leaves most of them empty in every GEMM
    assert_mlp_matches(mlp_errors(make_inputs(requires_grad=True)))


@pytest.mark.parametrize("routing", ["uniform"])
def test_moe_mlp_takes_bf16_probs(make_inputs: Callable[..., MoeInputs]) -> None:
    # routing weights straight from a bf16 router: the kernels read them in
    # fp32, and their gradient must come back in bf16
    assert_mlp_matches(mlp_errors(make_inputs(requires_grad=True, probs_dtype=torch.bfloat16)))


@pytest.mark.parametrize("expert", [Expert.gpt_oss])
@pytest.mark.parametrize("routing", ["uniform"])
def test_moe_mlp_takes_fp32_biases(make_inputs: Callable[..., MoeInputs]) -> None:
    assert_mlp_matches(mlp_errors(make_inputs(requires_grad=True, bias_dtype=torch.float32)))


def test_split_layout_is_the_same_math(shape: MoeShape, tokens: int) -> None:
    inputs = moe_inputs(shape, tokens).oracle()

    out = reference.moe_mlp(*inputs.leaves()[:5], inputs.routing, inputs.expert, inputs.b1, inputs.b2)
    s = inputs.split()
    out_split = reference.moe_mlp(*s.leaves()[:5], s.routing, s.expert, s.b1, s.b2, split=True)

    assert rel_err(out_split, out) < 1e-12


def saturating(shape: MoeShape, tokens: int) -> MoeInputs:
    """gpt-oss inputs whose preacts often pass the clamp, with its exact bounds planted.

    w1 is scaled up so a large share of preacts saturate. The first
    4 * len(CLAMP_BOUNDS) columns get zero weights, so their preacts are exactly
    b1: each bound as a gate with up = 1, then as an up with gate = 1.
    """
    inputs = moe_inputs(shape, tokens)
    n = len(CLAMP_BOUNDS)
    bounds = torch.tensor(CLAMP_BOUNDS, device="cuda", dtype=inputs.b1.dtype)
    w1 = inputs.w1 * 6
    w1[:, : 4 * n] = 0
    b1 = inputs.b1.clone()
    b1[:, 0 : 2 * n : 2], b1[:, 1 : 2 * n : 2] = bounds, 1.0
    b1[:, 2 * n : 4 * n : 2], b1[:, 2 * n + 1 : 4 * n : 2] = 1.0, bounds
    inputs = inputs._replace(w1=w1, b1=b1)
    for t in inputs.leaves():
        t.requires_grad_(True)
    return inputs


@pytest.mark.parametrize("expert", [Expert.gpt_oss])
def test_gpt_oss_clamp_matches_oracle(shape: MoeShape, tokens: int) -> None:
    inputs = saturating(shape, tokens)

    o = inputs.oracle()
    preact, _ = reference.moe_up(o.x, o.w1, o.rstd, o.routing, o.expert, o.b1)
    gate, up = reference.gate_up(preact, split=False)
    assert ((gate >= GPT_OSS_LIMIT) | (up.abs() >= GPT_OSS_LIMIT)).double().mean() > 0.05
    assert up_error(inputs) < TOL
    assert_mlp_matches(mlp_errors(inputs))
