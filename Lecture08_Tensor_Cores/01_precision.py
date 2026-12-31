# Lecture 08, Demo 1: why we multiply in FP16, but add up in FP32
# Run: python 01_precision.py     (needs only NumPy, no GPU)
import numpy as np


def to_bf16(x):
    """Round an FP32 number to BF16: the same number, but without the last 16 bits."""
    bits = np.array([x], dtype=np.float32).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)[0]


def as_fp16(x):
    with np.errstate(over="ignore"):
        return np.float16(x)


print("One number in three formats")
for x in (0.1234, 100000.0):
    print(f"  {x:<10}  FP32: {np.float32(x):<12}  FP16: {as_fp16(x):<10}  BF16: {to_bf16(x)}")

# Add 0.1234 ten thousand times. The right answer is 1234.
value = np.float16(0.1234)
sum16 = np.float16(0.0)
sum32 = np.float32(0.0)
for _ in range(10000):
    sum16 = np.float16(sum16 + value)       # add up in FP16
    sum32 = np.float32(sum32 + value)       # the same FP16 input, but add up in FP32

print("\nAdd 0.1234 ten thousand times (right answer: 1234)")
print(f"  FP16 input, FP16 sum: {sum16:.2f}")
print(f"  FP16 input, FP32 sum: {sum32:.2f}")
