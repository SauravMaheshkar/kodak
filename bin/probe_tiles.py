#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["modal>=1.4"]
# ///
"""Repro: a RowVecReduce in a packed_cd_b16x2 epilogue hangs the GPU at 256x192 tiles.

Launches CODA's own swiglu backward epilogue, dswiglu_preact_zdz_epi, at
every config CODA's autotuner would try, dense and on the grouped varlen mainloop
. A second epilogue adds a RowVecReduce of the gate and up gradients,
the bias gradient of a biased expert. Every config runs in a process of its own
with a timeout, so a hang costs one config, and every config that finishes
is checked against fp64.

    ./bin/probe_tiles.py                          # every epilogue and layout
    ./bin/probe_tiles.py --epilogue zdz --layout varlen

    local ──▶ probe(epilogue, layout)            one H100 container per pair
                ├─ probe_tiles.py --config 0  ──▶ RESULT {...}
                ├─ probe_tiles.py --config 1  ──▶ no result in time: a hang
                └─ ...                            a worker pool, one process per config

Seen on H100, coda-kernels v0.3.1, quack 0.6.5+fork.1, cutlass-dsl 4.9.0: CODA's
epilogue passes all 74 configs in both layouts; with the RowVecReduce, all six
256x192 configs (every cluster shape and scheduler) hang, dense and varlen alike,
and the other 68 pass. Exits 1 if any config hangs, fails or is wrong.
"""

import argparse
import itertools
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Literal, get_args

import modal

CODA_REF = "v0.3.1"
GPU = "H100!"  # "!" pins the SKU: plain H100 may land on an H200
REMOTE_PATH = "/root/probe_tiles.py"
# M = rows, K = model dim, N = ffn width (C and D are 2N wide, packed gate/up pairs)
M, K, N = 2048, 576, 576
EXPERTS = 8
# 1.5 bf16 epsilons of the largest value
TOL = 1.5 * 2**-7

Epilogue = Literal["zdz", "zdz_dbias"]
Layout = Literal["dense", "varlen"]
Status = Literal["ok", "wrong", "hang", "error"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.10.0",
        f"coda-kernels @ git+https://github.com/open-lm-engine/coda-kernels.git@{CODA_REF}",
        "nvidia-cutlass-dsl==4.9.0",
    )
    .add_local_file(__file__, REMOTE_PATH)
)
app = modal.App("coda-tile-probe", image=image)


@dataclass(frozen=True)
class Outcome:
    index: int
    tile: tuple[int, int]
    config: str
    status: Status
    # per output: max |kernel - oracle| / max |oracle|
    errors: dict[str, float]
    detail: str = ""


# ---- one config, in its own process on the GPU


def epilogue(name: Epilogue):
    """CODA's epilogue as shipped, or the same with the gate and up gradients summed over rows."""
    from coda.core.gemm.epilogues import dswiglu_preact_zdz_epi
    from quack.activation import dswiglu
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.math import pack, unpack
    from quack.epilogue.ops import ColVecReduce, RowVecReduce

    if name == "zdz":
        return dswiglu_preact_zdz_epi

    @gemm_epilogue(
        outputs=("postact",),
        reduces={
            "zdz": ColVecReduce("zdz"),
            "dbias_gate": RowVecReduce("dbias_gate"),
            "dbias_up": RowVecReduce("dbias_up"),
        },
        mode="packed_cd_b16x2",
    )
    def dswiglu_preact_zdz_dbias_epi(acc, c):
        x, y = unpack(c)
        dx, dy, out = dswiglu(x, y, acc)
        return {"D": pack(dx, dy), "postact": out, "zdz": dx * x + dy * y, "dbias_gate": dx, "dbias_up": dy}

    return dswiglu_preact_zdz_dbias_epi


def problem(layout: Layout) -> dict:
    """dout (M, K), the weight (N, K) or (E, N, K), the saved preact (M, 2N) as interleaved gate/up pairs."""
    import torch

    g = torch.Generator(device="cuda").manual_seed(0)
    p = {
        "A": torch.randn(M, K, device="cuda", generator=g).bfloat16(),
        "B": (torch.randn(N, K, device="cuda", generator=g) / K**0.5).bfloat16(),
        # wide enough that silu sees both its tails
        "C": (4 * torch.randn(M, 2 * N, device="cuda", generator=g)).bfloat16(),
        "cu_seqlens_m": None,
    }
    if layout == "varlen":
        p["B"] = (torch.randn(EXPERTS, N, K, device="cuda", generator=g) / K**0.5).bfloat16()
        counts = torch.bincount(torch.randint(EXPERTS, (M,), device="cuda", generator=g), minlength=EXPERTS)
        p["cu_seqlens_m"] = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).int()
    return p


def candidates(p: dict) -> list:
    """The configs CODA's epilogue_autotune would try for this launch."""
    from coda.core.gemm.gemm_interface import GEMM_CONFIGS, prune_gemm_configs
    from quack.autotuner import AutotuneConfig

    named = {k: v for k, v in p.items() if v is not None}
    configs = prune_gemm_configs([AutotuneConfig(config=c) for c in GEMM_CONFIGS], named, prune_fn=None)
    return [c.kwargs["config"] for c in configs]


def describe(config) -> str:
    scheduler = "dynamic" if config.is_dynamic_persistent else "static"
    pingpong = " pingpong" if config.pingpong else ""
    return f"{config.tile_m}x{config.tile_n} cluster {config.cluster_m}x{config.cluster_n} {scheduler}{pingpong}"


def oracle(p: dict) -> dict:
    """Every output in fp64: dh = dout @ W^T, then swiglu's backward on the preact pairs."""
    import torch

    A, C, cu = p["A"].double(), p["C"].double(), p["cu_seqlens_m"]
    if cu is None:
        dh, bounds = A @ p["B"].double().T, [0, M]
    else:
        bounds = cu.tolist()
        dh = torch.cat([A[lo:hi] @ w.double().T for (lo, hi), w in zip(itertools.pairwise(bounds), p["B"], strict=True)])
    x, y = C[:, 0::2], C[:, 1::2]
    dx = dh * y * torch.sigmoid(x) * (1 + x * (1 - torch.sigmoid(x)))
    dy = dh * torch.nn.functional.silu(x)
    out = {
        "D": torch.stack((dx, dy), -1).flatten(-2),
        "postact": torch.nn.functional.silu(x) * y,
        "zdz": (dx * x + dy * y).sum(-1),
    }
    # summed over all rows dense, per expert under varlen
    out["dbias_gate"], out["dbias_up"] = (
        torch.stack([t[lo:hi].sum(0) for lo, hi in itertools.pairwise(bounds)]).squeeze(0) for t in (dx, dy)
    )
    return out


def rel_err(out, ref) -> float:
    return ((out.double() - ref).abs().max() / ref.abs().max()).item()


def run_config(name: Epilogue, layout: Layout, index: int) -> Outcome:
    import torch
    from quack.gemm_config import cta_tile_shape_m

    p = problem(layout)
    config = candidates(p)[index]

    print("CONFIG", describe(config), flush=True)
    mod, cu = epilogue(name), p["cu_seqlens_m"]
    D, postact = torch.empty_like(p["C"]), p["C"].new_empty(M, N)

    tile_m = cta_tile_shape_m(config.tile_m, config.cluster_m, config.device_capacity, False)
    sinks = {
        s: torch.empty(
            op.sink_alloc_shape((M,), N, tile_m, config.tile_n, num_seqs=EXPERTS if cu is not None and op.dim == 1 else None),
            dtype=torch.float32,
            device="cuda",
        )
        for s, op in mod.sinks.items()
    }
    mod.gemm(
        A=p["A"],
        B=p["B"],
        D=D,
        C=p["C"],
        epi_args={"postact": postact, **sinks},
        tile_M=config.tile_m,
        tile_N=config.tile_n,
        tile_K=config.tile_k,
        cluster_M=config.cluster_m,
        cluster_N=config.cluster_n,
        pingpong=config.pingpong,
        is_dynamic_persistent=config.is_dynamic_persistent,
        max_swizzle_size=config.max_swizzle_size,
        tile_count_semaphore=torch.zeros(1, dtype=torch.int32, device="cuda") if config.is_dynamic_persistent else None,
        cu_seqlens_m=cu,
    )
    torch.cuda.synchronize()
    got = {"D": D, "postact": postact} | {
        s: op.host_finalize_varlen(sinks[s], cu, tile_m) if cu is not None and op.dim == 1 else op.host_finalize(sinks[s])
        for s, op in mod.sinks.items()
    }
    ref = oracle(p)
    errors = {k: rel_err(v, ref[k]) for k, v in got.items()}
    status = "ok" if max(errors.values()) < TOL else "wrong"
    return Outcome(index, (config.tile_m, config.tile_n), describe(config), status, errors)


# ---- every config, in one container per (epilogue, layout)


@app.function(gpu=GPU, cpu=16, timeout=40 * 60)
def probe(name: Epilogue, layout: Layout, timeout: int, workers: int) -> list[dict]:
    configs = candidates(problem(layout))

    def run(index: int) -> dict:
        config = configs[index]
        tile = (config.tile_m, config.tile_n)
        cmd = [sys.executable, REMOTE_PATH, "--epilogue", name, "--layout", layout, "--config", str(index)]
        try:
            done = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout, cwd="/root")
        except subprocess.TimeoutExpired:
            return asdict(Outcome(index, tile, describe(config), "hang", {}, f"no result in {timeout}s"))
        result = next((line for line in done.stdout.splitlines() if line.startswith("RESULT ")), None)
        if done.returncode != 0 or result is None:
            last = (done.stderr.strip().splitlines() or ["no output"])[-1]
            return asdict(Outcome(index, tile, describe(config), "error", {}, last[:300]))
        return json.loads(result.removeprefix("RESULT "))

    start = time.time()
    with ThreadPoolExecutor(workers) as pool:
        outcomes = list(pool.map(run, range(len(configs))))
    print(f"{name} {layout}: {len(configs)} configs in {time.time() - start:.0f}s", flush=True)
    return outcomes


# ---- the report, locally


def report(name: Epilogue, layout: Layout, outcomes: list[Outcome]) -> bool:
    """Print a per-tile summary; return whether every config passed."""
    statuses = get_args(Status)
    by_tile: dict[tuple[int, int], list[Outcome]] = defaultdict(list)
    for o in outcomes:
        by_tile[o.tile].append(o)
    counts = ", ".join(f"{sum(o.status == s for o in outcomes)} {s}" for s in statuses)
    print(f"\n{name} {layout}: {len(outcomes)} configs, {counts}")
    print(f"  {'tile':<9} {'configs':>7} {'ok':>4} {'wrong':>6} {'hang':>5} {'error':>6} {'worst err':>10}")
    for tile, group in sorted(by_tile.items()):
        n = {s: sum(o.status == s for o in group) for s in statuses}
        worst = max((max(o.errors.values()) for o in group if o.errors), default=None)
        print(
            f"  {tile[0]}x{tile[1]:<5} {len(group):>7} {n['ok']:>4} {n['wrong']:>6} {n['hang']:>5} {n['error']:>6} "
            f"{f'{worst:.1e}' if worst is not None else '-':>10}"
        )
    bad = [o for o in outcomes if o.status != "ok"]
    for o in bad:
        detail = o.detail or ", ".join(f"{k} {v:.1e}" for k, v in o.errors.items())
        print(f"  {o.status:<5} #{o.index} {o.config}: {detail}")
    return not bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epilogue", choices=get_args(Epilogue), nargs="+", default=list(get_args(Epilogue)))
    parser.add_argument("--layout", choices=get_args(Layout), nargs="+", default=list(get_args(Layout)))
    parser.add_argument("--timeout", type=int, default=150, help="seconds per config, compile included")
    parser.add_argument("--workers", type=int, default=12, help="configs compiling and running at once")
    parser.add_argument("--config", type=int, help=argparse.SUPPRESS)  # set by probe() in a child process
    args = parser.parse_args()

    if args.config is not None:
        outcome = run_config(args.epilogue[0], args.layout[0], args.config)
        print("RESULT " + json.dumps(asdict(outcome)), flush=True)
        return

    runs = [(e, layout) for e in args.epilogue for layout in args.layout]
    with modal.enable_output(), app.run():
        results = list(probe.starmap((e, layout, args.timeout, args.workers) for e, layout in runs))
    passed = True
    for (e, layout), outcomes in zip(runs, results, strict=True):
        passed &= report(e, layout, [Outcome(**o | {"tile": tuple(o["tile"])}) for o in outcomes])
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
