import torch
from gemv import gemv

A = torch.tensor([[1.0, 2, 3], [4, 5, 6], [7, 8, 9]], device="cuda")
x = torch.tensor([1.0, 2, 3], device="cuda")
print("Small example:", gemv(A, x).tolist())

A = torch.randn(1000, 768, device="cuda")
x = torch.randn(768, device="cuda")
torch.testing.assert_close(gemv(A, x), A @ x, rtol=1e-4, atol=1e-3)
print("PASS: our CUDA kernel matches PyTorch")

# A transposed matrix is not contiguous. The wrapper fixes that.
B = torch.randn(768, 1000, device="cuda").T
torch.testing.assert_close(gemv(B, x), B @ x, rtol=1e-4, atol=1e-3)
print("PASS: a transposed matrix works too")
