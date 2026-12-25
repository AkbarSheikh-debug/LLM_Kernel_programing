# Lecture 3 run commands (Windows PowerShell)

Open a new terminal in VS Code (profile **CUDA (Lecture 3)**). It starts in this folder
with the compiler already loaded. In any other PowerShell, first run:

```powershell
cd C:\Users\Akbar\Desktop\Youtube\LLM_Kernel_programing\Lecture3
. .\setup-env.ps1
```

## Shortcut

```powershell
.\run.ps1 1      # one demo (1 to 8)
.\run.ps1 all    # all demos in order
```

## Full commands, to show on screen

```powershell
nvidia-smi
nvcc --version
mkdir build -Force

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
