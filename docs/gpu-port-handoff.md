# Handoff: CuPy GPU port of the spectral MHD solver

## Goal and how I want to work
I'm porting `spectral_method_solver` (2D incompressible resistive MHD, pseudospectral,
`rfft2`/`irfft2`, ETDRK4 by default) from NumPy to CuPy on an RTX 4070 (12 GB). Target:
Orszag–Tang at 2048² and larger (`experiments/orszag-tang.yml`, RK4, nt=5590).

This is a learning project. **I write the code; you review it.**
- Don't implement changes for me unless I explicitly ask. Review my diffs, find the
  first real bug, and give hints from light to heavy.
- Answer API/tooling questions directly.
- Before each optimization, ask me for my predicted speedup; after it, compare with the measurement.

## Performance model (from my study sessions; approximate 4070 specs)
- Bandwidth ~504 GB/s; FP64 ~0.45 TFLOP/s (1/64 of FP32); FP32 ~29 TFLOP/s.
  FP64 balance point ≈ 0.89 FLOP/B.
- Pointwise products (e.g. `-vx*dwzdx - vy*dwzdy`): I ≈ 3/40 = 0.075 FLOP/B → memory-bound.
  Fused: 40 B/pt (~0.33 ms at 2048²). Unfused with temporaries: 88 B/pt (~0.73 ms).
  → Kernel fusion (`cp.fuse` / `ElementwiseKernel`) ≈ 2× on pointwise work.
- FP64 FFT at 2048²: ~0.51 ms arithmetic vs ≥0.13 ms memory → **compute-bound** on the 4070.
  FP32 FFT: memory-bound, ~65 µs (~7.8× faster). ~20 FFTs/RHS × ~22,000 RHS ⇒ FFTs dominate.
- FP32 caveat: round-off ~6e-8 dominates truncation/time-stepping (~1e-10); energy-budget
  residual floor ~1e-7–1e-6; E(k) noise plateau at ~1e-14 of the peak. Check the FP64
  spectrum tail before considering FP32.
- Memory: ~1.5 GB at 2048² (FP64), ~6 GB at 4096², ~24 GB at 8192² (doesn't fit).
  RK4.step keeps 18 spectral fields alive; accumulating `x_new` incrementally and
  freeing a/b/c early → ~10–12.
- Overheads: CuPy is asynchronous. Turning a GPU value into a Python value (`float()`,
  `if cfl > 1`, print) forces a sync. Minor at 2048², but compute `_cfl`/`_diagnostics`
  only at save steps.
- Benchmarking: synchronize around timed code, warm up first (cuFFT plan caching),
  use `cupyx.profiler.benchmark`.

## Decisions
- Install: `uv add "cupy-cuda12x[ctk]"` (plain `cupy-cuda12x` failed: no CUDA libs). Works.
- **Array convention: time first everywhere.** Fields are `(Ny, Nx)`, stacks are
  `(n_t, Ny, Nx)`, spatial transforms act on the last two axes `(-2, -1)`. HDF5 output is
  already time-first; the solver side (`solver/fft2d.py` uses `axes=(0, 1)` and
  `_broadcastable_mask` for time-last) must be refactored to match.
  Do this as its own commit, before any GPU work.
- Correctness first: FP64 regression test against a frozen NumPy reference.
  Expected agreement ~1e-14–1e-12 (different summation order), TOL = 1e-10.

## Current state of the test harness (not yet passing)
- `tests/regression.yml`: Orszag–Tang 256², dt=4.3e-4, nt=200, nt_save=25, eta=nu=1e-3,
  rk4. (The `notes` field says "−2π to 2π" but the domain is [−π, π); fix the comment.)
- `tests/conftest.py`:
  - `reference` fixture (session scope): `RunReader` on
    `outputs/orszag-tang_outputs/2026-11-25/06-41-05/run.h5`, returns `{"A": run.A, "w": run.vorticity()}`.
    TODO: confirm that run's `params.json` matches `regression.yml`, then copy it to
    `tests/data/reference.h5` and point the fixture there.
  - `gpu_run` fixture (session scope): calls `run_experiment.main(argparse.Namespace(
    config=..., output_dir=<tmp dir>, show_init_conds=False))`.
    TODO: `main` writes into a timestamped subfolder, so open
    `next(out.rglob("run.h5"))` instead of `RunReader(out)`.
- `tests/test_gpu.py`: `rel_l2_err`, `rel_linf_err` (with abs), TOL=1e-10, parametrized
  over field ∈ {w, A} × snapshot index in `range(nt // nt_save)`.
  TODO: index with `[snap]` (time-first), not `[..., step]`; add a guard asserting the
  snapshot count (8 vs 9, depending on whether t=0 is saved); add assert messages;
  rename `step` → `snap`.
- **Current failure:** `RunReader._lap` in `solver/io_hdf5.py` calls
  `np.fft.irfft2(-self._k2 * fh, s=field.shape)` on a time-first stack `(8, 256, 129)`.
  Fix: `s=field.shape[-2:]`. Default axes and k2 broadcasting are already correct for
  time-first. Verify a single snapshot gives the same result as before.
- Run from repo root: `uv run pytest -v`. On unmodified NumPy code, all errors should be 0.

## Next steps, in order (one commit each, regression test green after each)
1. Fix the harness TODOs above; get `pytest` passing on pure NumPy (errors = 0).
2. Time-first refactor of `fft2d.py` and any time-last code; tests still exactly 0.
3. Correct CuPy port using the `xp` pattern (`cp.get_array_module`), file by file:
   `fft2d.py`, `utils/params.py`, `integrators/*` incl. `etd_coeffs.py`, `fft_solver.py`.
   Keep state, k-grids, dealias mask and ETD coefficients on the GPU. `.get()` only in
   the HDF5 writer. Add `cupy` to the test's backend parametrization (skip if unavailable).
   Also add a short 2048² run (10–20 steps) as a final check.
4. Baseline benchmark at 512²–4096² with `cupyx.profiler.benchmark`.
5. Remove per-step syncs; diagnostics only at save steps.
6. Fuse pointwise chains (predict ~2× on that work).
7. Count FFTs per RHS; remove redundant ones; batch (batch axis first).
8. RK4 memory: accumulate `x_new`, free a/b/c early (only needed for 8192²).
9. Only after checking the FP64 spectrum tail: consider FP32.

Keep a predicted-vs-measured table as you go.
