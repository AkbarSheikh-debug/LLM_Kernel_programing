# Lecture 12, Demo 8: three kinds of tests
import time

import torch

from matmul_layer import matmul

torch.manual_seed(0)

# 1. Unit test: the shape, the numbers, and the gradients
A = torch.randn(100, 70, device="cuda")
B = torch.randn(70, 50, device="cuda")
C = matmul(A, B)
assert C.shape == (100, 50)
assert torch.allclose(C, A @ B, atol=1e-3)
print("Unit test, numbers:    PASS")

a = torch.randn(5, 4, device="cuda", dtype=torch.float64, requires_grad=True)
b = torch.randn(4, 3, device="cuda", dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(matmul, (a, b))
print("Unit test, gradients:  PASS")


# 2. Integration test: train a tiny model with PyTorch, and with our kernel
def train(multiply):
    torch.manual_seed(1)
    x = torch.randn(64, 32, device="cuda")
    y = torch.randn(64, 1, device="cuda")
    W1 = torch.randn(32, 16, device="cuda", requires_grad=True)
    W2 = torch.randn(16, 1, device="cuda", requires_grad=True)
    for _ in range(50):
        loss = ((multiply(torch.relu(multiply(x, W1)), W2) - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            for w in (W1, W2):
                w -= 0.01 * w.grad
                w.grad = None
    return loss.item()


loss_torch, loss_ours = train(torch.mm), train(matmul)
assert abs(loss_torch - loss_ours) < 0.01
print(f"Integration test:      PASS   loss {loss_torch:.4f} and {loss_ours:.4f}")


# 3. Performance test: did somebody make it slower?
def average_ms(multiply, repeats=20):
    X = torch.randn(1024, 1024, device="cuda")
    for _ in range(5):
        multiply(X, X)                  # warm up
    torch.cuda.synchronize()            # wait before we start the clock
    start = time.perf_counter()
    for _ in range(repeats):
        multiply(X, X)
    torch.cuda.synchronize()            # and wait before we stop it
    return (time.perf_counter() - start) * 1000 / repeats


print(f"Speed, 1024 x 1024:    PyTorch {average_ms(torch.mm):.3f} ms, ours {average_ms(matmul):.3f} ms")
