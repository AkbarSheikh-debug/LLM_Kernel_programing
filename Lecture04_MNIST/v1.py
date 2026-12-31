"""MNIST MLP training with PyTorch CUDA: reference implementation."""
from pathlib import Path
import math
import time
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TRAIN_SIZE, EPOCHS, BATCH_SIZE, LR = 10_000, 10, 8, 1e-2
MEAN, STD = 0.1307, 0.3081

def read_data():
    X = np.fromfile(DATA / "X_train.bin", np.float32).reshape(60_000, 784)[:TRAIN_SIZE]
    y = np.fromfile(DATA / "y_train.bin", np.int32)[:TRAIN_SIZE]
    X = ((X - MEAN) / STD).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.reshape(x.shape[0], 784)
        return self.fc2(self.relu(self.fc1(x)))  # logits; CrossEntropyLoss applies log-softmax

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def main():
    if not (DATA / "X_train.bin").exists():
        raise SystemExit("Data missing. Run: python v0.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    X_cpu, y_cpu = read_data()
    X, y = X_cpu.to(device), y_cpu.to(device)
    model = MLP().to(device)

    # Load shared [input, output] weights and transpose for nn.Linear's [out, in] layout.
    with torch.no_grad():
        model.fc1.weight.copy_(torch.from_numpy(np.fromfile(DATA / "W1.bin", np.float32).reshape(784, 256).T.copy()).to(device))
        model.fc1.bias.copy_(torch.from_numpy(np.fromfile(DATA / "b1.bin", np.float32)).to(device))
        model.fc2.weight.copy_(torch.from_numpy(np.fromfile(DATA / "W2.bin", np.float32).reshape(256, 10).T.copy()).to(device))
        model.fc2.bias.copy_(torch.from_numpy(np.fromfile(DATA / "b2.bin", np.float32)).to(device))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    timing = {k: 0.0 for k in ("forward", "loss", "backward", "update")}
    start_total = time.perf_counter()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        n_batches = math.ceil(TRAIN_SIZE / BATCH_SIZE)
        for batch in range(n_batches):
            lo, hi = batch * BATCH_SIZE, min((batch + 1) * BATCH_SIZE, TRAIN_SIZE)
            xb, yb = X[lo:hi], y[lo:hi]
            optimizer.zero_grad(set_to_none=True)

            t = time.perf_counter()
            logits = model(xb)
            sync(device)
            timing["forward"] += time.perf_counter() - t

            t = time.perf_counter()
            loss = criterion(logits, yb)
            total_loss += float(loss.detach().cpu())
            timing["loss"] += time.perf_counter() - t

            t = time.perf_counter()
            loss.backward()
            sync(device)
            timing["backward"] += time.perf_counter() - t

            t = time.perf_counter()
            optimizer.step()
            sync(device)
            timing["update"] += time.perf_counter() - t

        print(f"Epoch {epoch}: loss={total_loss / n_batches:.4f}")

    total = time.perf_counter() - start_total
    print(f"Total training time: {total:.3f} s")
    for name, value in timing.items():
        print(f"{name:>10}: {value:.3f} s")

if __name__ == "__main__":
    main()
