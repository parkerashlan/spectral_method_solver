# Session 1 Summary: GPU Performance Model for the MHD Solver

Nov 21, 2026 · @ashlan

At 2048² on the RTX 4070, pointwise work is memory-bound and FP64 FFTs are compute-bound, so the biggest wins are kernel fusion, fewer FFTs, and (if the physics allows) FP32.

## Results by block

| Block | Key result |
| --- | --- |
| 1. Parallelism | Pointwise products need only their own grid point, so they are perfectly parallel. A direct 2D DFT costs N⁴; splitting it into column then row passes reuses shared partial sums and costs 2N³, 1024× less at N = 2048. The stages are parallel inside, but need a synchronization between them, where threads on different SMs exchange data through main GPU memory. |
| 2. Roofline | The pointwise term has intensity I = 3 FLOP / 40 B = 0.075, vs the 4070's FP64 balance point of about 0.89, so it is memory-bound at about 8% of FP64 peak. Unfused temporaries raise traffic from 40 to 88 B per point, 2.2× slower. FP64 FFTs at 2048² are compute-bound (0.51 ms arithmetic vs 0.13 ms minimum memory time). |
| 3. Precision | FP32 FFTs become memory-bound and about 7.8× faster than FP64. FP32 round-off (about 6×10⁻⁸) swamps truncation and time-stepping error (about 10⁻¹⁰), raises the energy-budget residual floor to roughly 10⁻⁷–10⁻⁶, and puts a noise plateau in E(k) at about 10⁻¹⁴ of the peak. |
| 4. Memory capacity | About 1.5 GB at 2048², scaling as N²: about 6 GB at 4096² (fits) and 24 GB at 8192² (doesn't fit). Shorter array lifetimes in RK4 cut 18 live spectral fields to 10–12 but don't change speed. Fusion and FP32 cut both memory and bytes moved. |
| 5. Overheads | CuPy work is asynchronous. Turning a GPU value into a Python value (`if cfl > 1`, `print`, `float()`) forces a sync, a device-to-host copy, and a GPU idle bubble of tens of µs. That's under 1% per step at 2048², but large at 128². |
| 6. Benchmarking | Naive timing measures only launch overhead. Synchronize before and after the timed code, warm up first (cuFFT plans, kernel compilation), and use `cupyx.profiler.benchmark` to separate CPU and GPU time. |

## Worked numbers

These are estimates at 2048² (N\_tot = 4.19×10⁶ points), using approximate RTX 4070 specs: 504 GB/s, 0.45 TFLOP/s FP64, 29 TFLOP/s FP32.

Roofline: the attainable rate is the lower of the compute peak and the memory feed rate.

```latex
\text{attainable FLOP/s} = \min\left(P_{\text{peak}},\; I \cdot B_{\text{mem}}\right), \qquad I_{\text{balance}} = \frac{P_{\text{peak}}}{B_{\text{mem}}} \approx 0.89 \ \text{FLOP/B (FP64)}
```

| Quantity | Estimate | How it was obtained |
| --- | --- | --- |
| Direct 2D DFT work | N⁴ ≈ 1.8×10¹³ | N² outputs × N² terms |
| Two-stage DFT work | 2N³ ≈ 1.7×10¹⁰ | N² g values × N terms + N² outputs × N terms |
| Fused pointwise term | 0.33 ms | 40 B × N\_tot ÷ 504 GB/s |
| Unfused pointwise term | 0.73 ms | 88 B × N\_tot ÷ 504 GB/s |
| FP64 FFT, arithmetic | 0.51 ms | 2.5 N\_tot log₂ N\_tot ÷ 0.45 TFLOP/s |
| FP64 FFT, minimum memory | 0.13 ms | 66 MB ÷ 504 GB/s |
| FP32 FFT, arithmetic | 8 µs | 2.3×10⁸ FLOP ÷ 29 TFLOP/s |
| FP32 FFT, minimum memory | 65 µs | 33 MB ÷ 504 GB/s |
| FFT time over the Orszag-Tang run, FP64 | ≥ 4 min | 20 FFTs × 22,000 RHS × 0.51 ms |
| E(k) noise floor, FP32 | \~10⁻¹⁴ of the peak | (10⁻⁷)², since energy goes as amplitude squared |
| GPU memory, FP64 | 1.5 / 6 / 24 GB | at 2048² / 4096² / 8192² |

## Implications for tomorrow's port

The port should keep everything on the GPU, then cut FFTs and bytes moved, and measure each change against the estimates above.

- [ ] Port with the `xp` pattern; keep the state, wavenumber grids, dealias mask and ETD coefficients on the GPU
- [ ] Move data to the CPU only at `save_steps`; compute `_cfl` and `_diagnostics` only at save steps, or accumulate them on the GPU
- [ ] Count the FFTs per RHS and look for ones to remove or batch (put the batch axis first)
- [ ] Fuse the pointwise chains with `cp.fuse` or `ElementwiseKernel`; expect about 2× on that work
- [ ] In `RK4.step`, add terms into `x_new` as they become available and release `a`, `b`, `c` early (for 8192²)
- [ ] Benchmark at 512², 1024², 2048² and 4096² with `cupyx.profiler.benchmark`, after warm-up
- [ ] Before trying FP32: check that the FP64 E(k) at the dealiasing cutoff stays above about 10⁻¹⁴ of the peak, and that the energy-budget residual you rely on is well above 10⁻⁶
