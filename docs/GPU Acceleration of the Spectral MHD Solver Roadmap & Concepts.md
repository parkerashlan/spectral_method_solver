# GPU Acceleration of the Spectral MHD Solver: Roadmap & Concepts

Nov 19, 2026 · @ashlan

## Context and why it matters

The goal is to port the pseudospectral solver to CuPy on an RTX 4070, understanding why each change speeds it up. The target is the Orszag-Tang vortex (`experiments/orszag-tang.yml`): 2048² or larger, RK4, 5,590 steps.

The workload is large. RK4 makes 4 RHS evaluations per step, about 22,000 in total, each with roughly 15–20 FFTs. That is on the order of 400,000 FFTs on 4.2-million-point grids, plus many grid-sized pointwise operations.

A naive swap of `numpy` for `cupy` often gives a disappointing speedup. At this grid size, three things decide the result:

- **Memory bandwidth.** Most of the solver's operations are limited by how fast data moves, not by arithmetic.
- **FP64 throughput.** The 4070 runs double precision at about 1/64 of its single-precision rate, and the solver is all `float64`/`complex128`.
- **Memory traffic from temporary arrays.** Each intermediate array in a chain like `-vx*dwzdx - vy*dwzdy` costs a full write and read of 32 MB.

Understanding these lets you predict the speedup before coding and confirm it by measurement.

## Session 1 (tonight, about 4 hours): building a performance model

By the end of tonight you should be able to estimate the time for one RHS evaluation at 2048² on CPU and GPU, and say what limits each operation.

| Block | Time | Topic | Applied to your solver |
| --- | --- | --- | --- |
| 1 | \~45 min | **Parallelism and data dependence.** Which work splits into many independent pieces. CPU design (finish one task fast) vs GPU design (finish many tasks at once): cores, warps, threads. | Pointwise products vs FFTs in `_rhs` |
| 2 | \~75 min | **Memory-bound vs compute-bound.** Arithmetic intensity (FLOPs per byte moved) and the roofline model. GPU vs CPU memory bandwidth. FFT cost scaling and intensity. | Estimate one RHS at 2048²: bytes moved and FLOPs, CPU vs GPU |
| 3 | \~45 min | **Precision.** FP64 vs FP32 on consumer GPUs. Does the FP64 FFT become compute-bound on the 4070? Round-off error vs spectral truncation error. | `verify_energy.py` budgets, ETD/RK4 coefficients |
| 4 | \~30 min | **GPU memory capacity.** Counting live arrays. Fitting RK4 stages, derivatives and diagnostics in 12 GB at 2048² and 4096². | Array inventory of `_rhs` and the RK4 integrator |
| 5 | \~15 min | **Overheads (brief).** Launch latency, transfers and syncs; see the Overheads section. | Hidden syncs in `_cfl` and `_diagnostics` |
| 6 | \~30 min | **Benchmarking honestly.** Asynchronous execution, warm-up, cuFFT plan caching, `cupyx.profiler.benchmark`. | Design the CPU vs GPU benchmark for tomorrow |

## Session 2 (tomorrow, 2–3 hours): implementation

Tomorrow turns the model into code: a correct port first, then targeted optimizations, then a benchmark against tonight's predictions.

1. **Porting strategy (\~45 min).** Code that works with either NumPy or CuPy (the `xp` pattern). Keep the full state, wavenumber grids, dealias mask and integrator coefficients on the GPU. Move data to the CPU only at `save_steps`.
2. **Batched FFTs (\~30 min).** One FFT call over a stack of fields instead of many separate calls. Put the batch axis first so each 2D slice is contiguous in memory.
3. **Custom kernels (\~60 min).** Kernel fusion and why it helps memory-bound code. `cp.fuse`, `ElementwiseKernel` and `ReductionKernel` for the nonlinear products and energy diagnostics. When a `RawKernel` is justified. Never writing your own FFT.
4. **Benchmark (\~30 min).** Run at 512², 1024², 2048² and 4096², then compare against the Session 1 estimates.

**Is the time enough?** Yes, for a solid foundation, a correct port and one or two useful custom kernels. It is not enough to master raw CUDA C kernel writing, and your solver doesn't need that. If tonight runs long, move Block 3 (Precision) to tomorrow.

## Core concepts to understand before implementing

These are the ideas the port depends on. If each one makes sense, the code changes become mechanical and you will know why each one matters.

1. **Independent work is what parallelizes.** A GPU runs thousands of threads doing the same instruction on different data. An operation speeds up only if it splits into many independent pieces. Pointwise operations split trivially; FFTs need communication between grid points, so they use a staged algorithm that cuFFT already implements well.
2. **Arithmetic intensity decides the bottleneck.** Compare the FLOPs an operation does with the bytes it moves. If the intensity is below the hardware's balance point, memory bandwidth limits speed; above it, arithmetic does.
3. **Most of your solver is memory-bound.** `-vx*dwzdx - vy*dwzdy` does about 1 FLOP per 8–16 bytes. At 2048², arrays far exceed CPU cache, so both CPU and GPU are bandwidth-limited. The expected speedup is roughly the bandwidth ratio, not the FLOPs ratio.
4. **NumPy is mostly single-threaded.** `numpy.fft` and elementwise operations each use one core, so the real baseline is one CPU core, not the whole CPU. Keep this in mind when you interpret speedups.
5. **Temporaries cost memory traffic.** Each intermediate in `a*b - c*d` is a 32 MB write plus a read at 2048². Fusing a chain into one kernel reads the inputs once and writes the output once. This is the main reason to write custom kernels for your solver.
6. **FFTs belong to cuFFT.** Your job is to call it well: fewer, batched calls, cached plans and a contiguous layout. Removing one FFT per RHS saves about 22,000 FFTs over the run.
7. **FP64 is a weak point of consumer GPUs.** The 4070's FP64 rate is about 1/64 of its FP32 rate. Memory-bound kernels barely notice, but FP64 FFTs at large N may become limited by arithmetic. Switching to FP32 is a physics decision because it changes the noise floor of your energy-budget checks.
8. **Data must live on the GPU.** PCIe is about 20 times slower than GPU memory. Any implicit transfer or sync in the time loop stalls the pipeline.
9. **Measure, don't assume.** GPU calls return before the work finishes, so naive timing is wrong. Predict first, then benchmark with proper synchronization.

Arithmetic intensity, with I in FLOP/byte:

```latex
I = \frac{\text{floating-point operations}}{\text{bytes moved to and from memory}}, \qquad \text{attainable FLOP/s} = \min\left(P_{\text{peak}},\; I \cdot B_{\text{mem}}\right)
```

Here P\_peak is the peak arithmetic rate and B\_mem the memory bandwidth. FFT cost grows as about 5 N log₂ N FLOPs for a complex transform of N points, so its intensity grows slowly with log N.

## Overheads (minor at 2048², important later)

At 2048², fixed overheads are small next to the real work. Reading one 32 MB field from GPU memory takes about 64 µs, several times the cost of launching a kernel. They matter again for small grids (128²–256² tests and parameter scans), for many short runs, and for code with many tiny operations.

- **Kernel launch latency.** Each GPU operation costs about 5–20 µs to start, including CuPy's Python overhead. At 128² this exceeds the arithmetic itself, which is why small grids can run slower on the GPU than with NumPy. Fusion and batching reduce the number of launches.
- **CPU↔GPU transfers.** PCIe 4.0 delivers roughly 20–25 GB/s, vs about 504 GB/s inside the GPU. Transfer data only at `save_steps`.
- **Synchronization.** Converting a GPU value to a Python number (`float(cp.max(...))`, printing, `if` tests on GPU values) makes the CPU wait for the GPU to finish. In your solver, `_cfl` and the energy sums in `_diagnostics` do this each time they run. Compute them less often, or keep the results on the GPU and copy them back in batches.
- **Amdahl's law.** Code left on the CPU (HDF5 writes, Python loop logic) limits the total speedup no matter how fast the GPU parts get.
- **Memory allocation.** CuPy's memory pool reuses freed blocks, so repeated allocation is cheap after warm-up. Still, preallocating work arrays and using `out=` arguments avoids churn and makes memory use predictable.

## Key numbers reference

These are approximate values for back-of-envelope estimates. Hardware figures are typical specifications and were not looked up; confirm them with your own benchmarks.

| Quantity | Value | Notes |
| --- | --- | --- |
| RTX 4070 memory bandwidth | \~504 GB/s | GDDR6X, 12 GB |
| RTX 4070 FP32 peak | \~29 TFLOP/s |  |
| RTX 4070 FP64 peak | \~0.45 TFLOP/s | 1/64 of FP32 |
| Desktop DDR5 bandwidth, all cores | \~60–90 GB/s | dual channel |
| Single CPU core sustained bandwidth | \~15–25 GB/s | relevant for single-threaded NumPy |
| PCIe 4.0 x16 transfer | \~20–25 GB/s | effective |
| Kernel launch + CuPy overhead | \~5–20 µs | per operation |
| 2048² real field, `float64` | 32 MB |  |
| 2048² half spectrum, `complex128` | \~34 MB | 2048 × 1025 × 16 B |
| 4096² real field, `float64` | 128 MB |  |
| Orszag-Tang run | 5,590 steps × 4 RK4 stages | about 22,000 RHS evaluations |
