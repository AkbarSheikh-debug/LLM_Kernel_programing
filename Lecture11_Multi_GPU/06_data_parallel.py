# Lecture 11, Demo 6: data parallelism with real processes
# Run: python 06_data_parallel.py     (needs PyTorch)
#
# With 4 or more GPUs it uses NCCL. Without them, it uses 4 CPU processes, so it runs everywhere.
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4       # how many processes
BATCH = 256     # images in the complete batch


def make_model(device):
    torch.manual_seed(0)                                # everybody starts with the same weights
    return torch.nn.Sequential(torch.nn.Linear(784, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10)).to(device)


def gradients(model, x, y):
    model.zero_grad()
    torch.nn.functional.cross_entropy(model(x), y).backward()
    return [p.grad.clone() for p in model.parameters()]


def worker(rank, use_gpu):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29512"
    os.environ["USE_LIBUV"] = "0"                       # some Windows versions need this
    device = torch.device(f"cuda:{rank}" if use_gpu else "cpu")
    if use_gpu:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if use_gpu else "gloo", rank=rank, world_size=WORLD)

    # Everybody makes the same random batch, and then takes only its own part
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(BATCH, 784, generator=generator).to(device)
    y = torch.randint(0, 10, (BATCH,), generator=generator).to(device)
    n = BATCH // WORLD
    mine = slice(rank * n, (rank + 1) * n)

    model = make_model(device)
    grads = gradients(model, x[mine], y[mine])
    for g in grads:
        dist.all_reduce(g, op=dist.ReduceOp.SUM)        # add up the gradients of everybody
        g /= WORLD                                      # and make the average

    # Is it the same as one process with the complete batch?
    full = gradients(model, x, y)
    diff = max((a - b).abs().max().item() for a, b in zip(grads, full))
    for r in range(WORLD):
        dist.barrier()
        if r == rank:
            print(f"Process {rank} on {device}: images {mine.start} to {mine.stop - 1}, "
                  f"difference {diff:.1e}  {'PASS' if diff < 1e-5 else 'MISMATCH'}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    use_gpu = torch.cuda.device_count() >= WORLD and dist.is_nccl_available()
    print(f"{WORLD} processes, {'NCCL' if use_gpu else 'Gloo on the CPU'}")
    mp.spawn(worker, args=(use_gpu,), nprocs=WORLD)
