"""Prepare MNIST binary files and deterministic initial weights for Lecture 4.

Run once: python v0.py
This writes data/X_train.bin, data/y_train.bin, data/X_test.bin,
data/y_test.bin and initial parameter binaries used by every implementation.
"""
from pathlib import Path
import numpy as np
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

print("Downloading/loading MNIST...")
train = MNIST(root=str(DATA / "torchvision"), train=True, download=True, transform=ToTensor())
test = MNIST(root=str(DATA / "torchvision"), train=False, download=True, transform=ToTensor())

# Keep the source images in [0, 1]. Each implementation applies the same
# mean/std normalization immediately before training.
X_train = train.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
y_train = train.targets.numpy().astype(np.int32)
X_test = test.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
y_test = test.targets.numpy().astype(np.int32)

for name, array in {
    "X_train.bin": X_train,
    "y_train.bin": y_train,
    "X_test.bin": X_test,
    "y_test.bin": y_test,
}.items():
    array.tofile(DATA / name)

# Generate one deterministic set of He-uniform weights shared by all versions.
rng = np.random.default_rng(1)
def he_uniform(fan_in: int, fan_out: int) -> np.ndarray:
    limit = np.sqrt(6.0 / fan_in)
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)

W1 = he_uniform(784, 256)
b1 = np.zeros((256,), dtype=np.float32)
W2 = he_uniform(256, 10)
b2 = np.zeros((10,), dtype=np.float32)
for name, array in {
    "W1.bin": W1,
    "b1.bin": b1,
    "W2.bin": W2,
    "b2.bin": b2,
}.items():
    array.tofile(DATA / name)

(DATA / "metadata.txt").write_text(
    f"Training samples: {len(X_train)}\n"
    f"Test samples: {len(X_test)}\n"
    "Input dimensions: 784\nHidden dimensions: 256\nClasses: 10\n"
    "Training subset: first 10000 samples\nBatch size: 8\nEpochs: 10\n",
    encoding="utf-8",
)
print(f"Prepared MNIST data and shared initial weights in {DATA}")
