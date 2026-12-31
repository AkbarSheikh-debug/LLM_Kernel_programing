#!/bin/bash
#SBATCH --job-name=tensor_parallel
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00

# The names of these modules are different on every cluster
module load cuda
module load openmpi

srun --mpi=pmix ./nccl_tp
