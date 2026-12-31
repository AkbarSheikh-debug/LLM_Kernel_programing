# Lecture 12, Demo 7: call our kernel from Python
import numpy as np

import vector_add_ext

a = np.random.randn(1_000_000).astype(np.float32)
b = np.random.randn(1_000_000).astype(np.float32)

c = vector_add_ext.vector_add(a, b)

diff = np.abs(c - (a + b)).max()
print("Max difference:", diff, " PASS" if diff == 0 else " FAIL")

try:
    vector_add_ext.vector_add(a, b[:10])
except RuntimeError as error:
    print("Wrong sizes give a clear message:", error)
