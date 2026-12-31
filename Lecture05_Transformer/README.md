# Lecture 5: Transformer inference in CUDA

Small programs for the main ideas of Transformer inference, and our kernel called from PyTorch.

## Files

| File | What it shows |
|---|---|
| `01_gemv.cu` | Matrix times vector, one thread per output row |
| `02_topk.cu` | Top-K with insertion sort, one thread per token |
| `03_kv_cache.py` | Generation with and without a KV cache |
| `04_moe_router.py` | How a router picks two of eight experts |
| `python_binding/` | The GEMV kernel as a PyTorch function |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture05_Transformer
. ..\.venv\Scripts\Activate.ps1      # Python with PyTorch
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
Random test: max difference = 2.98023e-07
PASS: GPU matches CPU
```

### Top-K

```powershell
nvcc -O3 -arch=sm_120 02_topk.cu -o build\topk.exe; .\build\topk.exe
```

Output on an RTX 5080:

```text
Values:  [1.3, 0.9]
Indices: [2, 5]
PASS: GPU matches CPU
```

### KV cache

```powershell
python 03_kv_cache.py
```

Output on an RTX 5080:

```text
Same tokens: True
Without cache: K and V calculated for 6550 positions, 0.22 s
With cache:    K and V calculated for 115 positions, 0.02 s
Key cache, one layer [heads, tokens, head_dim]: (4, 115, 32)
KV cache, all 4 layers: 471,040 bytes
```

### Mixture-of-experts router

```powershell
python 04_moe_router.py
```

Output on an RTX 5080:

```text
Router scores:    [ 0.5 -0.2  1.3  0.8 -0.5  0.9  0.1 -1. ]
After softmax:    [0.13 0.06 0.28 0.17 0.05 0.19 0.09 0.03]
Chosen experts:   [2 5]
Their weights:    [0.6 0.4]
Output shape:     (4,)
Best expert before a tiny change: 3
Best expert after a tiny change:  5
```

### Call the kernel from Python

The first command builds the extension, which takes a while.

```powershell
cd python_binding
$env:DISTUTILS_USE_SDK = 1
pip install --no-build-isolation -e .
python test_gemv.py
cd ..
```

Output on an RTX 5080:

```text
Small example: [14.0, 32.0, 50.0]
PASS: our CUDA kernel matches PyTorch
PASS: a transposed matrix works too
```

## Notes

- Without `$env:DISTUTILS_USE_SDK = 1`, the extension build stops on Windows with a message about the VC environment.
- Times change from run to run and from computer to computer.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
