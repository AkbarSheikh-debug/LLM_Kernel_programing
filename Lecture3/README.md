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

If CUDA Toolkit is installed natively on Windows, open a PowerShell terminal and set it up once:

```powershell
cd LLM_Kernel_programing\Lecture3   # from the folder where you cloned the repo
. .\setup-env.ps1
mkdir build -Force
```

The leading dot in `. .\setup-env.ps1` is required: it loads the Visual Studio compiler into the current terminal.

Then copy the command for the demo you want. Each line compiles and runs one file.

```powershell
# 1. 2D matrix addition
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 01_matrix_add_2d.cu -o build\demo.exe; .\build\demo.exe

# 2. 3D volume addition
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 02_volume_add_3d.cu -o build\demo.exe; .\build\demo.exe

# 3. Matrix transpose
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 03_matrix_transpose.cu -o build\demo.exe; .\build\demo.exe

# 4. Naive GEMM
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 04_naive_gemm.cu -o build\demo.exe; .\build\demo.exe

# 5. Row softmax
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 05_row_softmax.cu -o build\demo.exe; .\build\demo.exe

# 6. 1D sliding window
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 06_sliding_window_1d.cu -o build\demo.exe; .\build\demo.exe

# 7. 2D sliding window
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 07_sliding_window_2d.cu -o build\demo.exe; .\build\demo.exe

# 8. 2D max pooling
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 08_max_pooling_2d.cu -o build\demo.exe; .\build\demo.exe
```

Or use the script, which loads the compiler for you:

```powershell
.\run.ps1 4      # one demo (1 to 8)
.\run.ps1 all    # demos 1 to 8 in order
```

Do not mix Windows executables with WSL/Linux commands. Keep the project and compiler environment consistent.

## See the calculations in the terminal

The numbered demos only print PASSED or MISMATCH. The programs in `extras/` print what happens inside.

| File | What it prints |
|---|---|
| `extras/04_naive_gemm_print.cu` | Matrices A and B, thread launch, every `k` step for all 30 outputs, matrix C |
| `extras/06_sliding_window_1d_print.cu` | Input and filter, thread launch, each window, every multiply and running sum |
| `extras/07_sliding_window_2d_print.cu` | Input, filter and output matrices (no step-by-step calculation) |

### Windows PowerShell

Run these from the `Lecture3` folder:

```powershell
. .\setup-env.ps1
mkdir build -Force

# Naive GEMM, step by step
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 extras\04_naive_gemm_print.cu -o build\demo.exe; .\build\demo.exe

# 1D sliding window, step by step
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 extras\06_sliding_window_1d_print.cu -o build\demo.exe; .\build\demo.exe

# 2D sliding window, matrices
nvcc -std=c++17 -O2 -lineinfo -arch=sm_120 extras\07_sliding_window_2d_print.cu -o build\demo.exe; .\build\demo.exe
```

### WSL / Linux

```bash
# Naive GEMM, step by step
nvcc -std=c++17 -O2 -lineinfo extras/04_naive_gemm_print.cu -o demo && ./demo

# 1D sliding window, step by step
nvcc -std=c++17 -O2 -lineinfo extras/06_sliding_window_1d_print.cu -o demo && ./demo

# 2D sliding window, matrices
nvcc -std=c++17 -O2 -lineinfo extras/07_sliding_window_2d_print.cu -o demo && ./demo
```

The GEMM output is long. To save it to a file, add `> output.txt` after `./demo` or `.\build\demo.exe`.

### Sample output (1D sliding window)

```text
output[0]  <- block 0, thread 0
window: [1] [2] [3] [4]  5   6   7   8   9   10   11
  k=0: input[ 0]= 1.00 * filter[0]= 0.50 =   0.50  -> sum =   0.50
  k=1: input[ 1]= 2.00 * filter[1]=-1.00 =  -2.00  -> sum =  -1.50
  k=2: input[ 2]= 3.00 * filter[2]= 2.00 =   6.00  -> sum =   4.50
  k=3: input[ 3]= 4.00 * filter[3]= 0.25 =   1.00  -> sum =   5.50
  GPU = 5.50, CPU = 5.50  OK
```

In the GEMM and 1D programs, the thread IDs and results come from the GPU. The `k` steps are replayed on the CPU so that they print in order.

## Important teaching notes

- These are intentionally small, correctness-first teaching examples, not performance benchmarks.
- The transpose is correct but has an inefficient/uncoalesced access pattern; tiled shared-memory transpose is an optimization topic.
- GEMM is naive: one thread computes one output and loops over K.
- Softmax subtracts the row maximum for numerical stability. Each output thread redundantly scans its row, intentionally illustrating a naive design.
- The sliding-window kernels do not reverse the filter. They implement cross-correlation, which is the convention commonly used by deep-learning convolution operators.
- Max pooling uses non-overlapping windows with stride equal to `poolDim`; incomplete border windows are discarded by integer output-size division.
