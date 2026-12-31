# Lecture 12: The CUDA toolbox

Reusable helpers, templates, debugging and profiling tools, and our own kernels in Python.

## Files

| File | What it shows |
|---|---|
| `cuda_utils.h` | The toolbox: error check, memory, timer, config, verify |
| `01_device_info.cu` | Which GPU do I have? |
| `02_memory_workflow.cu` | The way of the data, by hand and with the toolbox |
| `03_templated_gemm.cu` | One kernel, many tile sizes |
| `04_more_templates.cu` | static_assert, SFINAE, many inputs |
| `05_find_the_bug.cu` | A bug that says nothing |
| `06_profile_me.cu` | A program for Nsight Systems |
| `pybind_vector_add/` | Our kernel in Python with NumPy |
| `torch_matmul/` | Our kernel in PyTorch, with training |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture12_CUDA_Toolbox
. ..\.venv\Scripts\Activate.ps1      # Python with PyTorch
. ..\Lecture3\setup-env.ps1        # Visual Studio C++ compiler for nvcc
mkdir build -Force
```

## Run

### Device info

```powershell
nvcc -O3 -arch=sm_120 01_device_info.cu -o build\device_info.exe; .\build\device_info.exe
```

Output on an RTX 5080:

```text
GPUs that CUDA can use: 1

GPU 0: NVIDIA GeForce RTX 5080
  Compute Capability:       12.0   (compile with -arch=sm_120)
  Global memory:            15.9 GiB
  SMs:                      84
  Threads per block, max:   1024
  Threads per warp:         32
  Shared memory per block:  48 KiB
  L2 cache:                 64.0 MiB
  Tensor Cores with WMMA:   yes
  WGMMA (Hopper only):      no

I take GPU 0.
```

### Memory workflow

```powershell
nvcc -O3 -arch=sm_120 02_memory_workflow.cu -o build\memory_workflow.exe; .\build\memory_workflow.exe
```

Output on an RTX 5080:

```text
By hand: [6, 8, 10, 12]

toolbox, int             max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS
toolbox, float           max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS
toolbox, double          max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS
PASS: one kernel, three types
```

### Templated GEMM

```powershell
nvcc -O3 -arch=sm_120 03_templated_gemm.cu -o build\templated_gemm.exe; .\build\templated_gemm.exe
```

Output on an RTX 5080:

```text
        with
        [
            _Objty=float
        ]
C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025\include\xmemory(732): note: the template instantiation context (the oldest one first) is
03_templated_gemm.cu(70): note: see reference to function template instantiation or specialization 'std::vector<float,std::allocator<float>> cpu_gemm<float>(const std::vector<float,std::allocator<float>> &,const std::vector<float,std::allocator<float>> &,int,int,int)' being compiled
03_templated_gemm.cu(59): note: see reference to function template instantiation or specialization 'std::vector<float,std::allocator<float>>::vector<std::_Vector_iterator<std::_Vector_val<std::_Simple_types<_Ty>>>,0>(_Iter,_Iter,const _Alloc &)' being compiled
        with
        [
            _Ty=double,
            _Iter=std::_Vector_iterator<std::_Vector_val<std::_Simple_types<double>>>,
            _Alloc=std::allocator<float>
        ]
C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025\include\vector(702): note: see reference to function template instantiation or specialization 'void std::vector<float,std::allocator<float>>::_Construct_n<double*,double*>(const unsigned __int64,double *&&,double *&&)' being compiled
C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025\include\vector(2128): note: see reference to function template instantiation or specialization 'float *std::_Uninitialized_copy<_Ty,_Ty,std::allocator<float>>(_InIt,_Se,float *,_Alloc &)' being compiled
        with
        [
            _Ty=double *,
            _InIt=double *,
            _Se=double *,
            _Alloc=std::allocator<float>
        ]
C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025\include\xmemory(1926): note: see reference to function template instantiation or specialization 'void std::_Uninitialized_backout_al<_Alloc>::_Emplace_back<double&>(double &)' being compiled
        with
        [
            _Alloc=std::allocator<float>
        ]
C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025\include\xmemory(1868): note: see reference to function template instantiation or specialization 'void std::_Default_allocator_traits<_Alloc>::construct<_Ty,double&>(_Alloc &,_Objty *const ,double &)' being compiled
        with
        [
            _Alloc=std::allocator<float>,
            _Ty=float,
            _Objty=float
        ]
A: 1000 x 1100,  B: 1100 x 900

float, tile 8       0.528 ms     3752.0 GFLOPS   max error 2.00e-05   mean error 1.15e-06   wrong: 0   PASS
float, tile 16      0.427 ms     4637.7 GFLOPS   max error 2.00e-05   mean error 1.15e-06   wrong: 0   PASS
float, tile 32      0.504 ms     3926.4 GFLOPS   max error 2.00e-05   mean error 1.15e-06   wrong: 0   PASS
double, tile 16     2.209 ms      896.5 GFLOPS   max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS

PASS: all versions give the same answer
```

### More templates

```powershell
nvcc -O3 -arch=sm_120 -std=c++17 04_more_templates.cu -o build\more_templates.exe; .\build\more_templates.exe
```

Output on an RTX 5080:

```text
100 x 60 becomes a tile of 128 x 64, 32768 bytes
int + float:            [5, 7, 9]
int + float + double:   [12, 15, 18]
PASS
```

### Find the bug

```powershell
nvcc -O3 -g -arch=sm_120 05_find_the_bug.cu -o build\find_the_bug.exe; .\build\find_the_bug.exe
```

Output on an RTX 5080:

```text
1000 numbers, but 1024 threads
Without the check: 24 numbers of the neighbour are destroyed
With the check:    0 numbers of the neighbour are destroyed
PASS: we found the bug
```

### Profile me

```powershell
nvcc -O3 -arch=sm_120 06_profile_me.cu -o build\profile_me.exe; .\build\profile_me.exe
```

Output on an RTX 5080:

```text
4096000 numbers, the same work three times

1 small kernels, copy every time     21.602 ms
2 small kernels, wait every time     10.397 ms
3 one big kernel                      0.036 ms

version 1                max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS
version 1, CPU copy      max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS
version 2                max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS
version 3                max error 0.00e+00   mean error 0.00e+00   wrong: 0   PASS
```

### Our kernel with NumPy

```powershell
cd pybind_vector_add
python build.py
python test.py
cd ..
```

Output on an RTX 5080:

```text
...
Done: vector_add_ext.cp312-win_amd64.pyd
Max difference: 0.0  PASS
Wrong sizes give a clear message: The arrays must have the same size
```

### Our kernel in PyTorch, with training test

The test checks the numbers and gradients, trains a tiny two-layer model for 50 steps with both `torch.mm` and our kernel, then times both.

```powershell
cd torch_matmul
$env:DISTUTILS_USE_SDK = 1
python setup.py build_ext --inplace
python test.py
cd ..
```

Output on an RTX 5080:

```text
...
Unit test, numbers:    PASS
Unit test, gradients:  PASS
Integration test:      PASS   loss 1.3653 and 1.3653
Speed, 1024 x 1024:    PyTorch 0.082 ms, ours 0.616 ms
```

## Looking for problems

### A memory error: Compute Sanitizer

```powershell
compute-sanitizer .\build\find_the_bug.exe outside
```

The report starts like this:

```text
========= Invalid __global__ write of size 4 bytes
=========     at fill_wrong(float *, int)+0x90
=========     by thread (232,0,0) in block (3,0,0)
```

### A timeline: Nsight Systems

`nsys` is usually not on the Windows PATH, so use its full path. Change the version number to yours.

```powershell
& "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" profile --trace=cuda,nvtx -o build\my_profile .\build\profile_me.exe
```

It writes `build\my_profile.nsys-rep`. Open that file in Nsight Systems.

### Inside a kernel: Nsight Compute

Open the terminal **as Administrator**. Without that, `ncu` stops with `ERR_NVGPUCTRPERM`.

```powershell
ncu -o build\my_kernels .\build\templated_gemm.exe
```

## Notes

- In the last test our simple kernel is slower than PyTorch. That is expected: `torch.mm` uses cuBLAS.
- Without `$env:DISTUTILS_USE_SDK = 1`, the PyTorch extension build stops on Windows.
- Times change from run to run and from computer to computer.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
