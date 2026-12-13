from collections.abc import Callable

import pytest

torch = pytest.importorskip("torch", reason="the GPU tests run on Modal: uv run kodak-test")

from moe import Expert, route  # noqa: E402
from reference import MoeInputs, MoeShape, moe_inputs  # noqa: E402

SHAPES = {
    Expert.swiglu: MoeShape(dim=512, ffn=384, experts=8, top_k=2, expert=Expert.swiglu),
    # widths that are multiples of 64 but not powers of two, like gpt-oss's 2880
    Expert.gpt_oss: MoeShape(dim=576, ffn=576, experts=8, top_k=2, expert=Expert.gpt_oss),
}


@pytest.fixture
def tokens() -> int:
    return 1024


@pytest.fixture(params=list(Expert))
def expert(request) -> Expert:
    return request.param


@pytest.fixture
def shape(expert: Expert) -> MoeShape:
    return SHAPES[expert]


@pytest.fixture(params=["uniform", "skewed"])
def routing(request) -> str:
    return request.param


@pytest.fixture
def make_inputs(shape: MoeShape, tokens: int, routing: str) -> Callable[..., MoeInputs]:
    """
    Skewed routing sends every token to expert 1 and none to expert 0, so
    tiles straddle a huge segment, an empty one and small ones. Biases are
    O(1) rather than the benchmarks' 0.1, so a misplaced bias fails clearly
    instead of hiding under the tolerance.
    """

    def make(
        requires_grad: bool = False,
        bias_dtype: torch.dtype = torch.bfloat16,
        probs_dtype: torch.dtype = torch.float32,
    ) -> MoeInputs:
        inputs = moe_inputs(shape, tokens)
        inputs = inputs._replace(probs=inputs.probs.to(probs_dtype))
        if routing == "skewed":
            g = torch.Generator(device="cuda").manual_seed(1)
            others = torch.randint(2, shape.experts, (tokens, shape.top_k - 1), device="cuda", generator=g)
            experts = torch.cat([torch.ones_like(others[:, :1]), others], dim=1)
            inputs = inputs._replace(routing=route(experts, shape.experts))
        if inputs.b1 is not None:
            inputs = inputs._replace(b1=(inputs.b1 * 10).to(bias_dtype), b2=(inputs.b2 * 10).to(bias_dtype))
        for t in inputs.leaves():
            t.requires_grad_(requires_grad)
        return inputs

    return make
