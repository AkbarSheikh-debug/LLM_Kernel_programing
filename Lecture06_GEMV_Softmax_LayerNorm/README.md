# Lecture 6: GEMV, softmax and LayerNorm

Each program runs several versions of one operation, checks them against the CPU and prints the time of each.

## Files

| File | What it shows |
|---|---|
| `01_gemv.cu` | Naive, one warp per row, one block per row, float4 loads |
| `02_softmax.cu` | Naive, online, fused with shared memory, online with float4 |
| `03_layernorm.cu` | Naive, one warp per row, fused with shared memory |
| `reduce.h` | Warp and block reductions |
| `common.h` | Error checks, timing and copying |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture06_GEMV_Softmax_LayerNorm
. ..\Lecture3\setup-env.ps1        # Visual Studio C++ compiler for nvcc
mkdir build -Force
```

## Run

### GEMV

```powershell
nvcc -O3 -arch=sm_120 01_gemv.cu -o build\gemv.exe; .\build\gemv.exe
```

Output on an RTX 5080:

```text
Small example: y = [14, 32, 50]

Matrix: 4096 x 8192
1 naive                    0.788 ms      1.0x   PASS
2 one warp per row         0.257 ms      3.1x   PASS
3 one block per row        0.172 ms      4.6x   PASS
4 float4 loads             0.156 ms      5.1x   PASS
PASS: all versions match the CPU
```

### Softmax

```powershell
nvcc -O3 -arch=sm_120 02_softmax.cu -o build\softmax.exe; .\build\softmax.exe
```

Output on an RTX 5080:

```text
Small example: [0.0321, 0.0871, 0.2369, 0.6439]

Matrix: 4096 x 1024
1 naive                    0.400 ms      1.0x   PASS
2 online                   0.306 ms      1.3x   PASS
3 fused, shared memory     0.025 ms     15.7x   PASS
4 online + float4          0.021 ms     18.7x   PASS
PASS: all versions match the CPU
```

### LayerNorm

```powershell
nvcc -O3 -arch=sm_120 03_layernorm.cu -o build\layernorm.exe; .\build\layernorm.exe
```

Output on an RTX 5080:

```text
Small example: [-1.342, -0.447, 0.447, 1.342]

Matrix: 4096 x 768
1 naive                    0.367 ms      1.0x   PASS
2 one warp per row         0.022 ms     16.4x   PASS
3 fused, shared memory     0.033 ms     11.2x   PASS
PASS: all versions match the CPU
```

## Notes

- Keep all files in one folder.
- Times change from run to run and from computer to computer. The order of close versions can change too.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
