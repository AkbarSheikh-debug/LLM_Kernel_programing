# Lecture 9: Flash Attention

Online softmax in NumPy, Flash Attention as our own kernel, and PyTorch's version.

## Files

| File | What it shows |
|---|---|
| `01_online_softmax.py` | Online softmax and Flash Attention in NumPy |
| `02_flash_attention.cu` | Three normal kernels against one Flash Attention kernel |
| `03_pytorch_attention.py` | PyTorch's own Flash Attention |
| `common.h` | Error checks, timing and copying |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture09_Flash_Attention
. ..\.venv\Scripts\Activate.ps1      # Python with PyTorch
. ..\Lecture3\setup-env.ps1        # Visual Studio C++ compiler for nvcc
mkdir build -Force
```

## Run

### Online softmax

```powershell
python 01_online_softmax.py
```

Output on an RTX 5080:

```text
1. A separate softmax for each tile is wrong
   right answer: [0.076 0.028 0.01  0.207 0.076 0.028 0.01  0.563]  sum = 1.0
   per tile:     [0.237 0.087 0.032 0.644 0.112 0.041 0.015 0.831]  sum = 2.0

2. Online softmax: one tile after another
   tile [2. 1.]:  alpha = 0.0000   m = 2   l = 1.3679
   tile [3. 0.]:  alpha = 0.3679   m = 3   l = 1.5530
   the complete row at once:            l = 1.5530

3. The complete attention
   biggest difference: 3.9e-16   PASS
   numbers in the complete score matrix: 1,000,000
   numbers in one score tile:            2,048
```

### Flash Attention kernel

```powershell
nvcc -O3 -arch=sm_120 02_flash_attention.cu -o build\flash.exe; .\build\flash.exe
```

Output on an RTX 5080:

```text
N = 4096 tokens, 8 heads, d = 64
Complete score matrix, one head:          64.00 MiB
Shared memory of one Flash block:         48.38 KiB

1 standard attention      62.892 ms      1.0x   PASS
2 Flash Attention          2.833 ms     22.2x   PASS
Biggest difference between the two: 0.00004
PASS: both versions give the same answer
```

### PyTorch attention

```powershell
python 03_pytorch_attention.py
```

Output on an RTX 5080:

```text
N = 4096 tokens, 8 heads, d = 64
Standard math  :    6.377 ms   extra memory:   1184.0 MiB
Flash Attention:    0.430 ms   extra memory:      4.1 MiB
Biggest difference: 0.0001
```

## Notes

- `.\build\flash.exe 1000 4` runs 1000 tokens and 4 heads.
- The normal version stores a complete N x N matrix, so start with a small N if your GPU has little memory.
- Times change from run to run and from computer to computer.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
