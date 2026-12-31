# Lecture 09, Demo 3: PyTorch's own Flash Attention
# Run: python 03_pytorch_attention.py     (needs PyTorch with CUDA)
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

heads, N, d = 8, 4096, 64
Q, K, V = (torch.randn(1, heads, N, d, device="cuda", dtype=torch.float16) for _ in range(3))


def measure(name, backend):
    with sdpa_kernel(backend), torch.no_grad():
        try:
            out = F.scaled_dot_product_attention(Q, K, V)   # the first run only warms up
        except RuntimeError as error:
            print(f"{name}: not available in this PyTorch build ({str(error).splitlines()[0]})")
            return None
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            out = F.scaled_dot_product_attention(Q, K, V)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000 / 10
        extra = (torch.cuda.max_memory_allocated() - before) / 2**20
    print(f"{name}: {ms:8.3f} ms   extra memory: {extra:8.1f} MiB")
    return out


print(f"N = {N} tokens, {heads} heads, d = {d}")
a = measure("Standard math  ", SDPBackend.MATH)
b = measure("Flash Attention", SDPBackend.FLASH_ATTENTION)
if a is not None and b is not None:
    print(f"Biggest difference: {(a.float() - b.float()).abs().max().item():.4f}")
