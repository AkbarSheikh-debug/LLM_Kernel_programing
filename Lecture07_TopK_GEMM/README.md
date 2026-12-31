# Lecture 7: Top-K and GEMM

Each program runs several versions, checks them against the CPU and prints the speedup.

## Files

| File | What it shows |
|---|---|
| `01_topk.cu` | Naive selection, min-heap, parallel search |
| `02_gemm.cu` | Naive, remapped threads, shared-memory tiles, 1D tiles, 2D tiles, 2D tiles with float4 |
| `common.h` | Error checks, timing and copying |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture07_TopK_GEMM
. ..\Lecture3\setup-env.ps1        # Visual Studio C++ compiler for nvcc
mkdir build -Force
```

## Run

### Top-K

```powershell
nvcc -O3 -arch=sm_120 01_topk.cu -o build\topk.exe; .\build\topk.exe
```

Output on an RTX 5080:

```text
Values:    [80, 60, 50]
Positions: [3, 5, 1]

256 rows, N = 4096, K = 32
1 naive selection          5.633 ms      1.0x   PASS
2 min-heap                 0.316 ms     17.8x   PASS
3 parallel search          0.090 ms     62.6x   PASS
PASS: all versions match the CPU
```

### GEMM

```powershell
nvcc -O3 -arch=sm_120 02_gemm.cu -o build\gemm.exe; .\build\gemm.exe
```

Output on an RTX 5080:

```text
Small example: [19 22; 43 50]

Matrices: 1024 x 1024
1 naive                    4.932 ms      1.0x   PASS
2 remapped threads         0.614 ms      8.0x   PASS
3 shared-memory tiles      0.481 ms     10.3x   PASS
4 1D tiles, 8 x 1          0.238 ms     20.7x   PASS
5 2D tiles, 8 x 8          0.186 ms     26.5x   PASS
6 2D tiles + float4        0.180 ms     27.4x   PASS
PASS: all versions match the CPU
```

### GEMM with bigger matrices

Run after the build above. The CPU check takes a while.

```powershell
.\build\gemm.exe 4096
```

Output on an RTX 5080:

```text
Small example: [19 22; 43 50]

Matrices: 4096 x 4096
1 naive                  305.782 ms      1.0x   PASS
2 remapped threads        39.406 ms      7.8x   PASS
3 shared-memory tiles     31.265 ms      9.8x   PASS
4 1D tiles, 8 x 1         11.874 ms     25.8x   PASS
5 2D tiles, 8 x 8          6.974 ms     43.8x   PASS
6 2D tiles + float4        6.845 ms     44.7x   PASS
PASS: all versions match the CPU
```

## Notes

- Keep all files in one folder.
- Times change from run to run and from computer to computer.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
