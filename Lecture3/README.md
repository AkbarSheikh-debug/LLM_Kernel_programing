# Inferon Lecture 03 — Separate CUDA demos

Each `.cu` file is a complete, independent CUDA C++ program. Each includes:
- its own kernel;
- a small input example;
- host-side CPU reference computation;
- device allocation and host/device copies;
- kernel launch and CUDA error checks;
- CPU/GPU result comparison.

## Files and lecture order

| File | Demo |
|---|---|
| `01_matrix_add_2d.cu` | 2D matrix addition |
| `02_volume_add_3d.cu` | 3D volume addition |
| `03_matrix_transpose.cu` | Naive matrix transpose |
| `04_naive_gemm.cu` | Naive matrix multiplication |
| `05_row_softmax.cu` | Stable row-wise softmax (deliberately naive) |
| `06_sliding_window_1d.cu` | 1D valid sliding-window cross-correlation |
| `07_sliding_window_2d.cu` | 2D valid sliding-window cross-correlation |
| `08_max_pooling_2d.cu` | 2D max pooling |

## Build and run in WSL Ubuntu / VS Code

Open this folder in VS Code connected to WSL. In the VS Code terminal:

```bash
nvidia-smi
nvcc --version
```

Compile and run one demo at a time:

```bash
nvcc -std=c++17 -O2 -lineinfo 01_matrix_add_2d.cu -o demo
./demo
```

Replace the source filename for the demo you want to run. For example:

```bash
nvcc -std=c++17 -O2 -lineinfo 04_naive_gemm.cu -o demo
./demo
```

You can reuse the output name `demo` because each program is compiled and run separately.

For RTX 5080, if your installed NVCC supports the architecture target, you may explicitly add:

```bash
-arch=sm_120
```

For example:

```bash
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 01_matrix_add_2d.cu -o demo
```

If NVCC reports that `sm_120` is unsupported, remove `-arch=sm_120` and compile with the default target or update CUDA Toolkit.

## Windows PowerShell

If CUDA Toolkit is installed natively on Windows, use:

```powershell
nvcc -std=c++17 -O2 -lineinfo 01_matrix_add_2d.cu -o demo.exe
.\demo.exe
```

Do not mix Windows executables with WSL/Linux commands. Keep the project and compiler environment consistent.

## Important teaching notes

- These are intentionally small, correctness-first teaching examples, not performance benchmarks.
- The transpose is correct but has an inefficient/uncoalesced access pattern; tiled shared-memory transpose is an optimization topic.
- GEMM is naive: one thread computes one output and loops over K.
- Softmax subtracts the row maximum for numerical stability. Each output thread redundantly scans its row, intentionally illustrating a naive design.
- The sliding-window kernels do not reverse the filter. They implement cross-correlation, which is the convention commonly used by deep-learning convolution operators.
- Max pooling uses non-overlapping windows with stride equal to `poolDim`; incomplete border windows are discarded by integer output-size division.
- I have generated the source files but have not compiled them on your machine. Run them in your CUDA-enabled VS Code/WSL environment and share any compiler/runtime error if one appears.
