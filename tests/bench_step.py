"""
Benchmark one time step of the solver (not a pytest test: the file name does
not start with test_, so pytest won't collect it).

Run from the repo root, e.g.:
    uv run python tests/bench_step.py                  # 2048^2, gpu, rk4
    uv run python tests/bench_step.py --n 1024 --repeat 50
    uv run python tests/bench_step.py --backend cpu --n 512 --repeat 5

Reports, for the current code:
  - one full stepper.step (RK4: 1 call = 3 RHS evaluations inside the stepper)
  - one _rhs evaluation
  - calibration: one inverse fft2d and one complex pointwise pass, to check
    the performance model's per-FFT and per-pass estimates directly.

cupyx.profiler.benchmark warms up first (cuFFT plans, kernel compilation),
synchronizes around every repeat, and reports CPU and GPU time separately.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # so `python tests/bench_step.py` finds the solver packages

from cupyx.profiler import benchmark  # noqa: E402

from integrators.rk4 import RK4  # noqa: E402
from run_experiment import load_init_condition  # noqa: E402
from solver.fft_solver import INTEGRATORS, FFT2DSolver  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.params import Params  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark one solver step")
    p.add_argument("--config", default=REPO / "tests" / "regression_gpu.yml")
    p.add_argument("--n", type=int, default=2048, help="Grid size (Nx = Ny = n)")
    p.add_argument("--backend", default=None, help="Override config backend")
    p.add_argument("--repeat", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    return p.parse_args()


def build_solver(args):
    cfg = load_config(args.config)
    init_path = REPO / "init_conditions" / f"{cfg['initial_conditions']['name']}.py"
    w0, A0 = load_init_condition(init_path).init_functions()

    p = dict(cfg["params"])
    p["Nx"] = p["Ny"] = args.n
    if args.backend is not None:
        p["backend"] = args.backend
    params = Params(w0=w0, A0=A0, **p)
    return FFT2DSolver(params), params


def build_stepper(params):
    # Mirrors the stepper construction in FFT2DSolver.solve()
    name = params.integrator
    if name.endswith("-etd-approx"):
        return INTEGRATORS[name](
            coeffs=((params.visc1, params.visc2), (params.res1, params.res2)),
            dt=params.dt,
        )
    return INTEGRATORS[name](
        coeffs=(params.z_visc, params.z_res),
        dt=params.dt,
        filters=(params.visc_filter, params.res_filter),
    )


def ms(t):
    # mean and std in milliseconds; t has shape (n_repeat,)
    return f"{1e3 * t.mean():8.3f} ms ± {1e3 * t.std():6.3f}"


def report(label, result):
    gpu = result.gpu_times[0] if result.gpu_times.size else None
    line = f"{label:<34} CPU {ms(result.cpu_times)}"
    if gpu is not None:
        line += f"   GPU {ms(gpu)}"
    print(line)


def main():
    args = parse_args()
    solver, params = build_solver(args)
    xp = params.xp
    stepper = build_stepper(params)

    if not isinstance(stepper, RK4):
        # AB2/AB3 keep history between calls, so repeating step() on the same
        # input is not a fair benchmark; time _rhs only.
        print(f"Note: {params.integrator} keeps history; only _rhs is timed.")

    state = (
        solver.fft2d(params.w, inverse=False),
        solver.fft2d(params.A, inverse=False),
    )
    nonlin, _ = solver._rhs(state)
    rhs = lambda s: solver._rhs(s)[0]

    print(
        f"Grid {params.Nx}x{params.Ny}, backend={params.backend}, "
        f"integrator={params.integrator}, repeat={args.repeat}, warmup={args.warmup}\n"
    )

    kw = dict(n_repeat=args.repeat, n_warmup=args.warmup)

    if isinstance(stepper, RK4):
        # step() does not modify `state`, so it can be repeated on the same input.
        # A full time step in solve() is 1 _rhs + 1 step() = 4 RHS evaluations.
        report("stepper.step (3 RHS)", benchmark(stepper.step, (state, nonlin, rhs), **kw))
    report("_rhs (1 RHS)", benchmark(solver._rhs, (state,), **kw))

    # Calibration for the performance model
    spec = state[0]
    report(
        "calib: inverse fft2d, no mask",
        benchmark(solver.fft2d.func, (spec, params.Nx, params.Ny), {"inverse": True}, **kw),
    )
    report("calib: complex * real pass", benchmark(xp.multiply, (spec, params.k2), **kw))


if __name__ == "__main__":
    main()
