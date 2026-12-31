# LLM Kernel Programming: lecture code

Code for the YouTube lectures on writing CUDA kernels for large language models. Each lecture has its own folder and README with run commands and sample output.

| Lecture | Topic | Run commands |
|---|---|---|
| 3 | First CUDA kernels | [README](Lecture3/README.md) |
| 4 | MNIST training in raw CUDA | [README](Lecture04_MNIST/README.md) |
| 5 | Transformer inference | [README](Lecture05_Transformer/README.md) |
| 6 | GEMV, softmax, LayerNorm | [README](Lecture06_GEMV_Softmax_LayerNorm/README.md) |
| 7 | Top-K and GEMM | [README](Lecture07_TopK_GEMM/README.md) |
| 8 | Tensor Cores | [README](Lecture08_Tensor_Cores/README.md) |
| 9 | Flash Attention | [README](Lecture09_Flash_Attention/README.md) |
| 10 | Quantization | [README](Lecture10_Quantization/README.md) |
| 11 | Multi-GPU programming | [README](Lecture11_Multi_GPU/README.md) |
| 12 | The CUDA toolbox | [README](Lecture12_CUDA_Toolbox/README.md) |

## What you need

- An NVIDIA GPU
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (`nvcc`)
- Windows: Visual Studio with the C++ tools. Linux: GCC.
- Python 3.10 or newer, for the `.py` files

The Lecture 4 to 12 commands were tested on Windows 11 with an RTX 5080, CUDA 13.5, Python 3.12 and PyTorch 2.16.0 (cu132).

## One-time install (Windows PowerShell)

Run this in the repository folder. The PyTorch download is a few gigabytes.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install numpy pybind11 setuptools ninja
```

Use a PyTorch build whose CUDA major version matches your toolkit (`cu132` works with CUDA 13).

If PowerShell refuses to run the scripts, run this once in that terminal:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

## Every new terminal

Go into the lecture folder and load the tools. For example:

```powershell
cd Lecture06_GEMV_Softmax_LayerNorm
. ..\.venv\Scripts\Activate.ps1      # only needed for Python files
. ..\Lecture3\setup-env.ps1          # loads the Visual Studio compiler for nvcc
mkdir build -Force
```

Keep the leading dot and space. Each lecture README lists its own commands.

## VS Code tasks

With a `.cu` file open, **Ctrl+Shift+B** builds and runs it, if VS Code was started from the "x64 Native Tools Command Prompt" of Visual Studio. It does not work for the Lecture 4 `.cu` files, the Python extension files, or the NCCL file. Use the commands in the lecture README for those.

## If something goes wrong

| Message | What to do |
|---|---|
| `nvcc` or `cl` is not found | Load the compiler with `setup-env.ps1` |
| `No module named 'torch'` | Activate `.venv` |
| `no kernel image is available` | Add `-arch=sm_120` for an RTX 50 card |
| A file in `data/` can't be opened (Lecture 4) | Run `python v0.py` first, in that folder |
| `common.h` is not found | Run the command from inside the lecture folder |
