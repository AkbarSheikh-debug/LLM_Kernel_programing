# Lecture 10, Demo 3: granularity, calibration, AWQ and NF4
# Run: python 03_better_quantization.py     (no GPU needed)
import numpy as np

rng = np.random.default_rng(0)


def round_trip(x, limit, axis=None):
    """Quantize and dequantize. axis says which numbers share one scale."""
    biggest = np.abs(x).max(axis=axis, keepdims=axis is not None)
    scale = biggest / limit
    return np.clip(np.round(x / scale), -limit, limit) * scale


print("1. How many scales? (INT4, 256 x 4096 weights)")
sizes = rng.uniform(0.01, 0.2, (256, 1))                    # every row has its own size
W = rng.normal(size=(256, 4096)) * sizes
W[:, ::500] *= 4                                            # and a few big outliers
groups = W.reshape(256, 32, 128)
for name, back, scales in (
    ("one scale for all", round_trip(W, 7), 1),
    ("one scale per row", round_trip(W, 7, axis=1), 256),
    ("groups of 128", round_trip(groups, 7, axis=2).reshape(W.shape), 256 * 32),
):
    print(f"   {name:18s} {scales:5d} scales   MAE = {np.abs(W - back).mean():.4f}")

print("\n2. Min-max or percentile? (UINT8)")
normal = rng.uniform(0, 5, 990)
data = np.concatenate([normal, rng.normal(100, 1, 10)])     # ten outliers
for name, top in (("min-max", data.max()), ("99th percentile", np.sort(data)[989])):
    scale = top / 255
    q = np.clip(np.round(normal / scale), 0, 255)
    error = np.abs(normal - q * scale).mean()
    print(f"   {name:16s} range 0 to {top:5.1f}   the 990 normal values use {len(np.unique(q)):3d} levels   MAE = {error:.4f}")

print("\n3. The idea of AWQ (INT4, both weights share one scale)")
w = np.array([1.0, 0.35])
a = np.array([0.1, 25.0])                                   # the second activation is large
print(f"   right answer:            {w @ a:.2f}")
for name, s in (("normal INT4", 1.0), ("AWQ, second weight x 2", 2.0), ("wrong way, divided by 5", 0.2)):
    factor = np.array([1.0, s])
    q = np.round(w * factor / (np.abs(w * factor).max() / 7))
    back = q * np.abs(w * factor).max() / 7
    print(f"   {name:24s} {back @ (a / factor):.2f}   integers {q.astype(int)}")

print("\n4. INT4 or NF4? (one million weights, blocks of 64)")
NF4 = np.array([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])
x = rng.normal(0, 0.1, (15625, 64))
biggest = np.abs(x).max(axis=1, keepdims=True)
nearest = np.abs((x / biggest)[..., None] - NF4).argmin(axis=-1)
print(f"   INT4: MSE = {np.mean((x - round_trip(x, 7, axis=1)) ** 2):.7f}")
print(f"   NF4:  MSE = {np.mean((x - NF4[nearest] * biggest) ** 2):.7f}")
