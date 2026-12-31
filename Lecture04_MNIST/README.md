# Lecture 4: Training and verifying neural nets in raw CUDA

The same small network is trained on MNIST six ways, from PyTorch down to hand-written CUDA kernels.

**Network:** `784 -> 256 -> 10`, ReLU, softmax with cross-entropy.
**Training:** first 10,000 images, batch size 8, 10 epochs, SGD with learning rate 0.01.
All versions start from the same weights, so their losses should match.

**One training step:** forward pass (two matrix multiplications), loss, backward pass (gradients), weight update.

## Files

| File | What it shows |
|---|---|
| `v0.py` | Downloads MNIST and writes the data and starting weights to `data/` |
| `v1.py` | PyTorch on the GPU, the reference |
| `v2.py` | NumPy, with the forward and backward pass written by hand |
| `verify.py` | Checks the NumPy results and gradients against PyTorch |
| `v3.c` | Plain C, one CPU thread |
| `v4.cu` | Our own CUDA kernels |
| `v5.cu` | CUDA with cuBLAS for the matrix multiplications |
| `windows/posix_clock.h` | Windows only: supplies the Linux timer used by `v3.c`, `v4.cu` and `v5.cu` |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture04_MNIST
. ..\.venv\Scripts\Activate.ps1      # Python with PyTorch
. ..\Lecture3\setup-env.ps1        # Visual Studio C++ compiler for nvcc
mkdir build -Force
```

## Run

### Step 1: prepare the data (run this first)

Needs internet the first time.

```powershell
python v0.py
```

Output on an RTX 5080:

```text
Downloading/loading MNIST...
Prepared MNIST data and shared initial weights in ...\Lecture04_MNIST\data
```

### Step 2: train with PyTorch

```powershell
python v1.py
```

Output on an RTX 5080:

```text
Device: cuda
Epoch 0: loss=0.4222
Epoch 1: loss=0.2034
Epoch 2: loss=0.1430
Epoch 3: loss=0.1064
Epoch 4: loss=0.0818
Epoch 5: loss=0.0641
Epoch 6: loss=0.0508
Epoch 7: loss=0.0407
Epoch 8: loss=0.0331
Epoch 9: loss=0.0273
Total training time: 7.205 s
   forward: 1.350 s
      loss: 1.323 s
  backward: 3.220 s
    update: 0.994 s
```

### Step 3: train with NumPy

```powershell
python v2.py
```

Output on an RTX 5080:

```text
Epoch 0: loss=0.4222
Epoch 1: loss=0.2034
Epoch 2: loss=0.1430
Epoch 3: loss=0.1065
Epoch 4: loss=0.0818
Epoch 5: loss=0.0640
Epoch 6: loss=0.0508
Epoch 7: loss=0.0407
Epoch 8: loss=0.0331
Epoch 9: loss=0.0273
Total training time: 2.648 s
```

### Step 4: verify the hand-written gradients

```powershell
python verify.py
```

Output on an RTX 5080:

```text
PASS  first linear output      max_abs_diff=2.861e-06
PASS  ReLU output              max_abs_diff=2.384e-06
PASS  final logits             max_abs_diff=2.861e-06
PASS  Softmax probabilities    max_abs_diff=6.557e-07
PASS  loss                     max_abs_diff=4.768e-07
PASS  W1 gradient              max_abs_diff=8.941e-08
PASS  b1 gradient              max_abs_diff=3.725e-08
PASS  W2 gradient              max_abs_diff=4.768e-07
PASS  b2 gradient              max_abs_diff=5.402e-08

All NumPy forward and backward checks match the PyTorch reference within tolerance.
```

### Step 5: train in plain C

```powershell
cl /nologo /O2 /std:c11 /FIwindows\posix_clock.h v3.c /Fo:build\ /Fe:build\mnist_c.exe; .\build\mnist_c.exe
```

Output on an RTX 5080:

```text
Epoch 0 loss: 0.4222
Epoch 1 loss: 0.2034
Epoch 2 loss: 0.1430
Epoch 3 loss: 0.1064
Epoch 4 loss: 0.0818
Epoch 5 loss: 0.0641
Epoch 6 loss: 0.0508
Epoch 7 loss: 0.0407
Epoch 8 loss: 0.0331
Epoch 9 loss: 0.0273
Total training time: 20.005 seconds
```

### Step 6: train with our CUDA kernels

```powershell
nvcc -O3 -arch=sm_120 -include windows/posix_clock.h v4.cu -o build\mnist_cuda.exe; .\build\mnist_cuda.exe
```

Output on an RTX 5080:

```text
Epoch 0 loss: 0.4222
Epoch 1 loss: 0.2034
Epoch 2 loss: 0.1430
Epoch 3 loss: 0.1064
Epoch 4 loss: 0.0818
Epoch 5 loss: 0.0641
Epoch 6 loss: 0.0508
Epoch 7 loss: 0.0407
Epoch 8 loss: 0.0331
Epoch 9 loss: 0.0273
Total training time: 2.582 seconds
```

### Step 7: train with cuBLAS

```powershell
nvcc -O3 -arch=sm_120 -include windows/posix_clock.h v5.cu -o build\mnist_cublas.exe -lcublas; .\build\mnist_cublas.exe
```

Output on an RTX 5080:

```text
Epoch 0 loss: 0.4222
Epoch 1 loss: 0.2034
Epoch 2 loss: 0.1430
Epoch 3 loss: 0.1064
Epoch 4 loss: 0.0818
Epoch 5 loss: 0.0641
Epoch 6 loss: 0.0508
Epoch 7 loss: 0.0407
Epoch 8 loss: 0.0331
Epoch 9 loss: 0.0273
Total training time: 2.352 seconds
```

## On Linux or WSL

```bash
gcc -O3 -std=c11 v3.c -o mnist_c -lm && ./mnist_c
nvcc -O3 v4.cu -o mnist_cuda && ./mnist_cuda
nvcc -O3 v5.cu -o mnist_cublas -lcublas && ./mnist_cublas
```

## Notes

- Run all commands from this folder, because the programs look for `data/` here.
- The loss is the thing to compare. It goes down every epoch and matches between versions to about 0.0001.
- Times change from run to run and from computer to computer.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
- This is an independently written companion to the book chapter, not the author's code. The original is at https://github.com/Infatoshi/book.cu/tree/main/2_mnist. See `LICENSE.txt`.
