"""Shared modal runtime and benchmark harness.

To run tests:

    uv run kodak-test [pytest args]

"""

import statistics
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import modal

CODA_REF = "dbfbbfb1fe88856abce82eff9df53e4721a9bd8d"  # v0.3.1, which pins quack to HanGuo97/quack@341803c (v0.6.5+fork.1)
SONICMOE_REF = "371fcce5752b750b53e856a3f9ac9ed6d61eeaea"
RUNS = 30
TORCH_MODES = {"eager": None, "default": "default", "maa": "max-autotune-no-cudagraphs"}
GPU = "H100!" # "!" pins the SKU; plain "H100" may be silently upgraded to an H200

KERNEL_CACHE = "/cache"
kernel_cache = modal.Volume.from_name("kodak-kernel-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.10.0",
        f"coda-kernels @ git+https://github.com/open-lm-engine/coda-kernels.git@{CODA_REF}",
        "nvidia-cutlass-dsl==4.9.0",
        "pytest",
    )
    .uv_pip_install(f"sonic-moe @ git+https://github.com/Dao-AILab/sonic-moe.git@{SONICMOE_REF}", extra_options="--no-deps")
    .env({
        "QUACK_CACHE_DIR": f"{KERNEL_CACHE}/quack",
        # expandable segments are imp for the fp64 oracles next to gpt-oss's weights
        "PYTORCH_ALLOC_CONF": "expandable_segments:True"
    })
    .add_local_dir(Path(__file__).resolve().parents[1] / "tests", remote_path="/root/tests")
    .add_local_python_source("harness", "moe", "reference")
)
app = modal.App("kodak", image=image)
gpu_function = app.function(gpu=GPU, timeout=60 * 60, volumes={KERNEL_CACHE: kernel_cache})


@dataclass(frozen=True)
class Timing:
    ms: float
    spread: float
    rel_err: float | None


@dataclass(frozen=True)
class Row:
    label: str
    flops: int
    timings: dict[str, Timing]
    note: str = ""


def stack() -> str:
    """The GPU and the exact package versions a run used, for its report."""
    import subprocess
    from importlib.metadata import version

    import torch

    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, check=True
    ).stdout.strip()
    packages = ("torch", "triton", "nvidia-cutlass-dsl", "quack-kernels", "coda-kernels", "sonic-moe")
    return (
        f"{torch.cuda.get_device_name()}, driver {driver}, CUDA {torch.version.cuda}\n"
        + ", ".join(f"{p} {version(p)}" for p in packages)
        + f"\ncoda-kernels @ {CODA_REF[:7]}, sonic-moe @ {SONICMOE_REF[:7]}"
    )


def torch_variants(fn: Callable, label: str) -> dict[str, Callable]:
    """fn eager and compiled in each of TORCH_MODES, as torch/<label>/<mode>."""
    import torch

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    return {
        f"torch/{label}/{name}": fn if mode is None else torch.compile(fn, fullgraph=True, dynamic=False, mode=mode)
        for name, mode in TORCH_MODES.items()
    }


def measure(impls: dict[str, Callable[[], object]], references: dict[str, object]) -> dict[str, Timing]:
    """Time each impl with Triton's do_bench: the median of RUNS interleaved runs.

    Each impl named in `references` must return outputs shaped like its
    reference (a tensor or a tuple of them), and gets a relative error against it.
    """
    import torch
    import triton

    from reference import rel_err

    # warm up: inductor compiles and CODA autotunes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in impls.values():
            fn()
    torch.cuda.synchronize()

    errors = {name: rel_err(impls[name](), ref) for name, ref in references.items()}

    # interleave so clock and thermal drift hit every impl equally
    times: dict[str, list[float]] = {name: [] for name in impls}
    for _ in range(RUNS):
        for name, fn in impls.items():
            times[name].append(triton.testing.do_bench(fn, return_mode="median"))

    return {
        name: Timing(statistics.median(t), (q[2] - q[0]) / 2, errors.get(name))
        for name, t in times.items()
        for q in [statistics.quantiles(t, n=4)]
    }


def report(title: str, rows: list[Row]) -> None:
    """Each row's timings, with speedups over its fastest torch variant."""
    print(f"\n{title} (median ± half the interquartile range, over {RUNS} runs)")
    print(f"{'case':<16} {'impl':<34} {'ms':>16}  {'TFLOP/s':>8}  {'vs best torch':>14}  {'rel err':>8}")
    for row in rows:
        best = min((t.ms, name) for name, t in row.timings.items() if name.startswith("torch/"))
        print(f"{row.label}: best torch is {best[1]}" + (f", {row.note}" if row.note else ""))
        for name, t in row.timings.items():
            err = f"{t.rel_err:8.1e}" if t.rel_err is not None else f"{'-':>8}"
            print(
                f"{row.label:<16} {name:<34} {t.ms:8.4f} ±{t.spread:.4f}  "
                f"{row.flops / (t.ms * 1e9):8.1f}  {best[0] / t.ms:13.3f}x  {err}"
            )


@gpu_function
def run_tests(args: list[str]) -> int:
    import pytest

    return int(pytest.main(["/root/tests", "--import-mode=importlib", "-p", "no:cacheprovider", *args]))


def tests_main() -> None:
    with modal.enable_output(), app.run():
        sys.exit(run_tests.remote(sys.argv[1:]))
