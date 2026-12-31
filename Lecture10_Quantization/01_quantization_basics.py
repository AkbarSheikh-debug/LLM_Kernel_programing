# Lecture 10, Demo 1: quantize, dequantize, and measure the error
# Run: python 01_quantization_basics.py     (no GPU needed)
import numpy as np


def quantize(x, bits):
    """Symmetric: zero stays zero. INT8 uses -127..127, INT4 uses -7..7."""
    limit = 2 ** (bits - 1) - 1
    scale = np.abs(x).max() / limit
    q = np.clip(np.round(x / scale), -limit, limit).astype(np.int8)
    return q, scale


def dequantize(q, scale):
    return q * scale


print("1. Our small example")
w = np.array([1.2, -0.8, 2.5, -1.7])
q, scale = quantize(w, 8)
back = dequantize(q, scale)
print(f"   scale:     {scale:.6f}")
print(f"   weights:   {w}")
print(f"   INT8:      {q}")
print(f"   back:      {back.round(4)}")
print(f"   MSE:       {np.mean((w - back) ** 2):.7f}")
print(f"   MAE:       {np.mean(np.abs(w - back)):.4f}")

print("\n2. Fewer bits, bigger errors (one million weights)")
rng = np.random.default_rng(0)
w = rng.normal(0, 0.1, 1_000_000)
print(f"   FP32: {len(w) * 4 / 1e6:.1f} MB")
for bits in (8, 4):
    q, scale = quantize(w, bits)
    mae = np.mean(np.abs(w - dequantize(q, scale)))
    print(f"   INT{bits}: {len(w) * bits / 8 / 1e6:.1f} MB   {len(np.unique(q)):3d} different values   MAE = {mae:.5f}")

print("\n3. Two INT4 numbers in one byte")
q1, q2 = 3, -2
packed = ((q1 & 0xF) << 4) | (q2 & 0xF)
print(f"   {q1} = {q1 & 0xF:04b}   {q2} = {q2 & 0xF:04b}   packed = {packed:08b}")


def unpack(four_bits):
    return four_bits - 16 if four_bits & 0x8 else four_bits   # keep the sign


print(f"   unpacked: {unpack(packed >> 4)} and {unpack(packed & 0xF)}")
