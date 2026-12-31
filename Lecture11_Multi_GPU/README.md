# Lecture 11: Multi-GPU programming

Collectives, tensor parallelism, pipeline parallelism and data parallelism. Files 01 to 06 run with one GPU.

## Files

| File | What it shows |
|---|---|
| `01_collectives.py` | The six collective operations |
| `02_ring_and_tree.py` | AllReduce on a ring, step by step |
| `03_pipeline_schedule.py` | A slow and a fast pipeline |
| `04_tensor_parallel.cu` | Two ways to split a matrix |
| `05_pipeline.cu` | A pipeline with streams and events |
| `06_data_parallel.py` | Average the gradients of four processes |
| `07_nccl_tensor_parallel.cu` | Tensor parallelism with MPI and NCCL (Linux) |
| `job.sh` | SLURM job for file 07 |
| `common.h` | Error checks, timing and copying |

## Setup (Windows PowerShell)

Do the one-time install in the [main README](../README.md) first. Then, in each new terminal, from the repository folder:

```powershell
cd Lecture11_Multi_GPU
. ..\.venv\Scripts\Activate.ps1      # Python with PyTorch
. ..\Lecture3\setup-env.ps1        # Visual Studio C++ compiler for nvcc
mkdir build -Force
```

## Run

### Collectives

```powershell
python 01_collectives.py
```

Output on an RTX 5080:

```text
Broadcast: one GPU gives its data to everybody
   GPU 0:  [10, 20]                 ->  [10, 20]
   GPU 1:  []                       ->  [10, 20]
   GPU 2:  []                       ->  [10, 20]
   GPU 3:  []                       ->  [10, 20]
Gather: collect everything on one GPU
   GPU 0:  ['A']                    ->  ['A', 'B', 'C', 'D']
   GPU 1:  ['B']                    ->  ['B']
   GPU 2:  ['C']                    ->  ['C']
   GPU 3:  ['D']                    ->  ['D']
AllGather: collect everything on every GPU
   GPU 0:  ['A']                    ->  ['A', 'B', 'C', 'D']
   GPU 1:  ['B']                    ->  ['A', 'B', 'C', 'D']
   GPU 2:  ['C']                    ->  ['A', 'B', 'C', 'D']
   GPU 3:  ['D']                    ->  ['A', 'B', 'C', 'D']
Reduce: add up, the result goes to one GPU
   GPU 0:  [1]                      ->  [10]
   GPU 1:  [2]                      ->  [2]
   GPU 2:  [3]                      ->  [3]
   GPU 3:  [4]                      ->  [4]
AllReduce: add up, everybody gets the result
   GPU 0:  [1]                      ->  [10]
   GPU 1:  [2]                      ->  [10]
   GPU 2:  [3]                      ->  [10]
   GPU 3:  [4]                      ->  [10]
ReduceScatter: add up, everybody gets one part
   GPU 0:  [1, 2, 3, 4]             ->  [1111]
   GPU 1:  [10, 20, 30, 40]         ->  [2222]
   GPU 2:  [100, 200, 300, 400]     ->  [3333]
   GPU 3:  [1000, 2000, 3000, 4000] ->  [4444]

ReduceScatter + AllGather = AllReduce ? PASS
```

### Ring and tree

```powershell
python 02_ring_and_tree.py
```

Output on an RTX 5080:

```text
1. Ring AllReduce with four GPUs and four parts
   start :  [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]]
   add  1:  [[1, 1, 1, 5], [3, 2, 2, 2], [3, 5, 3, 3], [4, 4, 7, 4]]
   add  2:  [[1, 1, 8, 5], [3, 2, 2, 7], [6, 5, 3, 3], [4, 9, 7, 4]]
   add  3:  [[1, 10, 8, 5], [3, 2, 10, 7], [6, 5, 3, 10], [10, 9, 7, 4]]
   copy 1:  [[10, 10, 8, 5], [3, 10, 10, 7], [6, 5, 10, 10], [10, 9, 7, 10]]
   copy 2:  [[10, 10, 8, 10], [10, 10, 10, 7], [6, 10, 10, 10], [10, 9, 10, 10]]
   copy 3:  [[10, 10, 10, 10], [10, 10, 10, 10], [10, 10, 10, 10], [10, 10, 10, 10]]
   PASS

2. Ring or tree? (8 GPUs, a simple model: 5 us for each step, 50 GB/s)
       size    ring, 14 steps     tree, 6 steps   winner
       1 KB          0.070 ms          0.030 ms   tree
     100 KB          0.074 ms          0.042 ms   tree
       1 MB          0.105 ms          0.150 ms   ring
     100 MB          3.570 ms         12.030 ms   ring
       1 GB         35.070 ms        120.030 ms   ring
```

### Pipeline schedule

```powershell
python 03_pipeline_schedule.py
```

Output on an RTX 5080:

```text
One batch after another: 16 steps, GPUs busy 25% of the time
   GPU 0  B0 .. .. .. B1 .. .. .. B2 .. .. .. B3 .. .. ..
   GPU 1  .. B0 .. .. .. B1 .. .. .. B2 .. .. .. B3 .. ..
   GPU 2  .. .. B0 .. .. .. B1 .. .. .. B2 .. .. .. B3 ..
   GPU 3  .. .. .. B0 .. .. .. B1 .. .. .. B2 .. .. .. B3
With overlap: 7 steps, GPUs busy 57% of the time
   GPU 0  B0 B1 B2 B3 .. .. ..
   GPU 1  .. B0 B1 B2 B3 .. ..
   GPU 2  .. .. B0 B1 B2 B3 ..
   GPU 3  .. .. .. B0 B1 B2 B3

More batches make the pipeline better:
    1 batches:    4 steps ->  4 steps   1.00x faster
    4 batches:   16 steps ->  7 steps   2.29x faster
   16 batches:   64 steps -> 19 steps   3.37x faster
   64 batches:  256 steps -> 67 steps   3.82x faster
```

### Tensor parallel

```powershell
nvcc -O3 -arch=sm_120 04_tensor_parallel.cu -o build\tensor_parallel.exe; .\build\tensor_parallel.exe
```

Output on an RTX 5080:

```text
Real GPUs in this computer: 1, parts: 4
Some GPUs play more than one part, so this demo shows the idea, not the speed.

Small example: GPU 0 = [17, 22]   GPU 1 = [27, 32]

Matrices: 1024 x 1024
Weights on one GPU: 4.19 MB,  with 4 parts: 1.05 MB for each GPU
Split the columns, put the outputs side by side:  PASS
Split the rows, add the outputs:                  PASS
PASS: both ways give the same answer as one GPU
```

### Pipeline

```powershell
nvcc -O3 -arch=sm_120 05_pipeline.cu -o build\pipeline.exe; .\build\pipeline.exe
```

Output on an RTX 5080:

```text
Real GPUs in this computer: 1, stages: 4
Some GPUs play more than one stage, so do not expect a real speedup.
1 one GPU                 42.514 ms      1.0x   PASS
2 pipeline, waiting       42.973 ms      1.0x   PASS
3 pipeline, streams       44.894 ms      0.9x   PASS
PASS: all versions give the same answer
```

### Data parallel

PyTorch may print warnings about `use_libuv` or a socket. The `PASS` lines are what matter.

```powershell
python 06_data_parallel.py
```

Output on an RTX 5080:

```text
Process 0 on cpu: images 0 to 63, difference 6.5e-09  PASS
Process 1 on cpu: images 64 to 127, difference 6.5e-09  PASS
Process 2 on cpu: images 128 to 191, difference 6.5e-09  PASS
Process 3 on cpu: images 192 to 255, difference 6.5e-09  PASS
4 processes, Gloo on the CPU
```

### Real tensor parallelism with MPI and NCCL (`07_nccl_tensor_parallel.cu`)

This file does not build on native Windows. It needs Linux, MPI and NCCL.

On a Linux machine with several GPUs:

```bash
nvcc -O3 -ccbin mpicxx 07_nccl_tensor_parallel.cu -o nccl_tp -lcublas -lnccl
mpirun -np 8 ./nccl_tp      # -np = number of GPUs
```

On Windows with one GPU, you can run it in a container. Start Docker Desktop, then run this from this folder:

```powershell
docker run --rm --gpus all -v "${PWD}:/src:ro" nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -c "apt-get update -qq && apt-get install -y -qq --allow-change-held-packages libnccl-dev libnccl2 libopenmpi-dev openmpi-bin > /dev/null && cp -r /src /tmp/w && cd /tmp/w && nvcc -O3 -ccbin mpicxx 07_nccl_tensor_parallel.cu -o nccl_tp -lcublas -lnccl && mpirun --allow-run-as-root -np 1 ./nccl_tp"
```

With one process it prints (after the download and install messages):

```text
1 GPUs, weights on each GPU: 67.1 MB
Multiply and AllGather: 3.570 ms   PASS
```

One process shows that the program works, but nothing is split between GPUs.
`job.sh` is a SLURM job for a cluster. The module names differ between clusters.

## Notes

- With one GPU, files 04 and 05 let the same card play all the parts. The answers are right, but there is no speedup.
- Times change from run to run and from computer to computer.
- `-arch=sm_120` is for RTX 50 cards. On another card, remove it.
