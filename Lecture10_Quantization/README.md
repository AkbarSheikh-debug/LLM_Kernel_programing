# Lecture 10: Quantization

INT8, UINT8 and INT4 in NumPy and in CUDA kernels.

## Files

| File | What it shows |
|---|---|
| `01_quantization_basics.py` | Quantize, dequantize, MAE, MSE, bit packing |
| `02_quantize.cu` | Kernels for INT8, UINT8 with zero-point, and INT4 with groups |
| `03_better_quantization.py` | Granularity, percentile, AWQ, NF4 |
| `04_quantized_gemv.cu` | Matrix times vector with FP32, INT8 and INT4 weights |
| `common.h, reduce.h` | Shared helpers |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture10_Quantization
. ..\.venv\Scripts\Activate.ps1      # Python with PyTorch
. ..\Lecture3\setup-env.ps1        # Visual Studio C++ compiler for nvcc
mkdir build -Force
```

## Run

### Basics

```powershell
python 01_quantization_basics.py
```

Output on an RTX 5080:

```text
1. Our small example
   scale:     0.019685
   weights:   [ 1.2 -0.8  2.5 -1.7]
   INT8:      [ 61 -41 127 -86]
   back:      [ 1.2008 -0.8071  2.5    -1.6929]
   MSE:       0.0000253
   MAE:       0.0037

2. Fewer bits, bigger errors (one million weights)
   FP32: 4.0 MB
   INT8: 1.0 MB   245 different values   MAE = 0.00093
   INT4: 0.5 MB    15 different values   MAE = 0.01691

3. Two INT4 numbers in one byte
   3 = 0011   -2 = 1110   packed = 00111110
   unpacked: 3 and -2
```

### Quantize on the GPU

```powershell
nvcc -O3 -arch=sm_120 02_quantize.cu -o build\quantize.exe; .\build\quantize.exe
```

Output on an RTX 5080:

```text
Small example: [61, -41, 127, -86]

FP32 weights                67.1 MB
INT8, one scale             16.8 MB   MAE 0.00098   max error 0.00197   PASS
INT4, one scale              8.4 MB   MAE 0.01769   max error 0.03571   PASS
INT4, groups of 128          8.9 MB   MAE 0.00923   max error 0.03571   PASS

Values from -2 to 18: scale = 0.0784, zero-point = 26
-2 becomes 0,  18 becomes 255,  0 becomes 26 and comes back as 0.0

PASS: every number comes back with a small error
```

### Better quantization

```powershell
python 03_better_quantization.py
```

Output on an RTX 5080:

```text
1. How many scales? (INT4, 256 x 4096 weights)
   one scale for all      1 scales   MAE = 0.0642
   one scale per row    256 scales   MAE = 0.0292
   groups of 128       8192 scales   MAE = 0.0125

2. Min-max or percentile? (UINT8)
   min-max          range 0 to 101.4   the 990 normal values use  14 levels   MAE = 0.0958
   99th percentile  range 0 to   5.0   the 990 normal values use 252 levels   MAE = 0.0049

3. The idea of AWQ (INT4, both weights share one scale)
   right answer:            8.85
   normal INT4              7.24   integers [7 2]
   AWQ, second weight x 2   9.03   integers [7 5]
   wrong way, divided by 5  0.10   integers [7 0]

4. INT4 or NF4? (one million weights, blocks of 64)
   INT4: MSE = 0.0001157
   NF4:  MSE = 0.0000845
```

### Quantized GEMV

```powershell
nvcc -O3 -arch=sm_120 04_quantized_gemv.cu -o build\qgemv.exe; .\build\qgemv.exe
```

Output on an RTX 5080:

```text
Matrix: 8192 x 8192

1 FP32                     0.301 ms      1.0x   PASS
   weights    268.4 MB
2 INT8, scale per row      0.052 ms      5.8x   PASS
   weights     67.1 MB   average change of the output: 0.40%
3 INT4, groups of 128      0.043 ms      7.0x   PASS
   weights     35.7 MB   average change of the output: 7.05%

PASS: every kernel gives the answer of its own weights
```

## Notes

- `.\build\qgemv.exe 4096` runs a smaller test.
- Keep `common.h` and `reduce.h` in this folder.
- Times change from run to run and from computer to computer.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
