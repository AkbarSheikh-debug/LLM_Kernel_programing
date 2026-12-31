"""Verify NumPy forward/backward calculations against PyTorch on one MNIST batch."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MEAN, STD = 0.1307, 0.3081
BATCH = 8


def read(name: str, dtype, shape=None):
    values = np.fromfile(DATA / name, dtype=dtype)
    return values.reshape(shape) if shape is not None else values


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=1, keepdims=True)


def main() -> None:
    required = ["X_train.bin", "y_train.bin", "W1.bin", "b1.bin", "W2.bin", "b2.bin"]
    missing = [name for name in required if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing data files: {missing}. Run python v0.py first.")

    x = read("X_train.bin", np.float32, (60_000, 784))[:BATCH]
    y = read("y_train.bin", np.int32)[:BATCH]
    x = ((x - MEAN) / STD).astype(np.float32)
    W1 = read("W1.bin", np.float32, (784, 256)).copy()
    b1 = read("b1.bin", np.float32).copy()
    W2 = read("W2.bin", np.float32, (256, 10)).copy()
    b2 = read("b2.bin", np.float32).copy()

    # NumPy forward pass.
    z1_np = x @ W1 + b1
    a1_np = np.maximum(z1_np, 0.0)
    logits_np = a1_np @ W2 + b2
    probs_np = softmax(logits_np)
    loss_np = -np.log(np.clip(probs_np[np.arange(BATCH), y], 1e-7, 1.0)).mean()

    # NumPy backward pass.
    dz2_np = probs_np.copy()
    dz2_np[np.arange(BATCH), y] -= 1.0
    dz2_np /= BATCH
    dW2_np = a1_np.T @ dz2_np
    db2_np = dz2_np.sum(axis=0)
    da1_np = dz2_np @ W2.T
    dz1_np = da1_np * (z1_np > 0.0)
    dW1_np = x.T @ dz1_np
    db1_np = dz1_np.sum(axis=0)

    # PyTorch reference on CPU, using the same mathematical weight layout.
    tx = torch.tensor(x, dtype=torch.float32)
    ty = torch.tensor(y.astype(np.int64), dtype=torch.long)
    tw1 = torch.tensor(W1, dtype=torch.float32, requires_grad=True)
    tb1 = torch.tensor(b1, dtype=torch.float32, requires_grad=True)
    tw2 = torch.tensor(W2, dtype=torch.float32, requires_grad=True)
    tb2 = torch.tensor(b2, dtype=torch.float32, requires_grad=True)

    z1_t = tx @ tw1 + tb1
    a1_t = F.relu(z1_t)
    logits_t = a1_t @ tw2 + tb2
    loss_t = F.cross_entropy(logits_t, ty)
    loss_t.backward()

    comparisons = {
        "first linear output": (z1_np, z1_t.detach().numpy()),
        "ReLU output": (a1_np, a1_t.detach().numpy()),
        "final logits": (logits_np, logits_t.detach().numpy()),
        "Softmax probabilities": (probs_np, torch.softmax(logits_t.detach(), dim=1).numpy()),
        "loss": (np.array(loss_np), np.array(loss_t.item())),
        "W1 gradient": (dW1_np, tw1.grad.numpy()),
        "b1 gradient": (db1_np, tb1.grad.numpy()),
        "W2 gradient": (dW2_np, tw2.grad.numpy()),
        "b2 gradient": (db2_np, tb2.grad.numpy()),
    }

    failed = []
    for name, (left, right) in comparisons.items():
        ok = np.allclose(left, right, rtol=1e-4, atol=1e-5)
        max_diff = float(np.max(np.abs(left - right)))
        print(f"{'PASS' if ok else 'FAIL'}  {name:24s} max_abs_diff={max_diff:.3e}")
        if not ok:
            failed.append(name)

    if failed:
        raise SystemExit(f"Verification failed: {', '.join(failed)}")
    print("\nAll NumPy forward and backward checks match the PyTorch reference within tolerance.")


if __name__ == "__main__":
    main()
