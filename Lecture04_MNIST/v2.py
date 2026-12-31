"""Manual NumPy implementation of a two-layer MNIST MLP (CPU)."""
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TRAIN_SIZE, EPOCHS, BATCH_SIZE, LR = 10_000, 10, 8, 1e-2
MEAN, STD = 0.1307, 0.3081

def load_array(name, dtype, shape=None):
    arr = np.fromfile(DATA / name, dtype=dtype)
    return arr.reshape(shape) if shape else arr

def relu(x):
    return np.maximum(x, 0.0)

def relu_derivative(x):
    return (x > 0.0).astype(np.float32)

def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

def main():
    if not (DATA / "X_train.bin").exists():
        raise SystemExit("Data missing. Run: python v0.py")
    X = load_array("X_train.bin", np.float32, (60_000, 784))[:TRAIN_SIZE]
    y = load_array("y_train.bin", np.int32)[:TRAIN_SIZE]
    X = ((X - MEAN) / STD).astype(np.float32)
    W1 = load_array("W1.bin", np.float32, (784, 256)).copy()
    b1 = load_array("b1.bin", np.float32).copy()
    W2 = load_array("W2.bin", np.float32, (256, 10)).copy()
    b2 = load_array("b2.bin", np.float32).copy()

    start_total = time.perf_counter()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        n_batches = (TRAIN_SIZE + BATCH_SIZE - 1) // BATCH_SIZE
        for batch in range(n_batches):
            lo, hi = batch * BATCH_SIZE, min((batch + 1) * BATCH_SIZE, TRAIN_SIZE)
            xb, yb = X[lo:hi], y[lo:hi]
            batch_n = len(xb)

            # Forward pass. Keep pre-ReLU values for the backward pass.
            z1 = xb @ W1 + b1
            a1 = relu(z1)
            logits = a1 @ W2 + b2
            probs = softmax(logits)
            correct = np.clip(probs[np.arange(batch_n), yb], 1e-7, 1.0)
            epoch_loss += float(-np.mean(np.log(correct)))

            # Backward pass: dL/dlogits = (probabilities - one_hot) / batch.
            dz2 = probs.copy()
            dz2[np.arange(batch_n), yb] -= 1.0
            dz2 /= batch_n
            dW2 = a1.T @ dz2
            db2 = np.sum(dz2, axis=0)
            da1 = dz2 @ W2.T
            dz1 = da1 * relu_derivative(z1)
            dW1 = xb.T @ dz1
            db1 = np.sum(dz1, axis=0)

            # SGD update.
            W2 -= LR * dW2
            b2 -= LR * db2
            W1 -= LR * dW1
            b1 -= LR * db1

        print(f"Epoch {epoch}: loss={epoch_loss / n_batches:.4f}")

    print(f"Total training time: {time.perf_counter() - start_total:.3f} s")

if __name__ == "__main__":
    main()
