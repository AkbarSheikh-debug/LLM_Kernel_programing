# Lecture 09, Demo 1: online softmax, and Flash Attention in NumPy
# Run: python 01_online_softmax.py     (no GPU needed)
import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


print("1. A separate softmax for each tile is wrong")
row = np.array([2.0, 1, 0, 3, 2, 1, 0, 4])
wrong = np.concatenate([softmax(row[:4]), softmax(row[4:])])
print("   right answer:", softmax(row).round(3), " sum =", softmax(row).sum().round(3))
print("   per tile:    ", wrong.round(3), " sum =", wrong.sum().round(3))

print("\n2. Online softmax: one tile after another")
m, l = -np.inf, 0.0
for tile in (np.array([2.0, 1.0]), np.array([3.0, 0.0])):
    m_new = max(m, tile.max())
    alpha = np.exp(m - m_new)                       # the correction factor
    l = alpha * l + np.exp(tile - m_new).sum()
    m = m_new
    print(f"   tile {tile}:  alpha = {alpha:.4f}   m = {m:.0f}   l = {l:.4f}")
print(f"   the complete row at once:            l = {np.exp(np.array([2.0, 1, 3, 0]) - 3).sum():.4f}")


def standard_attention(Q, K, V):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    return softmax(S) @ V                           # S and P are complete N x N matrices


def flash_attention(Q, K, V, Br=32, Bc=64):
    N, d = Q.shape
    O = np.zeros((N, d))
    for i in range(0, N, Br):                       # on a GPU: one block for each i
        Qi = Q[i:i + Br]
        m = np.full((len(Qi), 1), -np.inf)          # running maximum
        l = np.zeros((len(Qi), 1))                  # running sum
        U = np.zeros((len(Qi), d))                  # running output
        for j in range(0, N, Bc):                   # march over the K and V tiles
            Kj, Vj = K[j:j + Bc], V[j:j + Bc]
            S = Qi @ Kj.T / np.sqrt(d)              # only a small tile
            m_new = np.maximum(m, S.max(axis=1, keepdims=True))
            alpha = np.exp(m - m_new)
            P = np.exp(S - m_new)
            l = alpha * l + P.sum(axis=1, keepdims=True)
            U = alpha * U + P @ Vj
            m = m_new
        O[i:i + Br] = U / l                         # divide only once, at the end
    return O


print("\n3. The complete attention")
rng = np.random.default_rng(0)
N, d = 1000, 64
Q, K, V = (rng.normal(size=(N, d)) for _ in range(3))
diff = np.abs(standard_attention(Q, K, V) - flash_attention(Q, K, V)).max()
print(f"   biggest difference: {diff:.1e}", "  PASS" if diff < 1e-10 else "  MISMATCH")
print(f"   numbers in the complete score matrix: {N * N:,}")
print(f"   numbers in one score tile:            {32 * 64:,}")
