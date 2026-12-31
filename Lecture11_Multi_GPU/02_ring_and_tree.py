# Lecture 11, Demo 2: AllReduce on a ring, and a comparison with a tree
# Run: python 02_ring_and_tree.py     (no GPU needed)
import math


def ring_all_reduce(gpus, verbose=True):
    P = len(gpus)
    data = [list(g) for g in gpus]                  # data[g][part]

    # Phase 1, ReduceScatter: send one part to the right, and add what comes in
    for step in range(P - 1):
        sent = [(g, (g - step) % P, data[g][(g - step) % P]) for g in range(P)]
        for g, part, value in sent:
            data[(g + 1) % P][part] += value
        if verbose:
            print(f"   add  {step + 1}:  {data}")

    # Phase 2, AllGather: send the finished parts around the ring
    for step in range(P - 1):
        sent = [(g, (g + 1 - step) % P, data[g][(g + 1 - step) % P]) for g in range(P)]
        for g, part, value in sent:
            data[(g + 1) % P][part] = value
        if verbose:
            print(f"   copy {step + 1}:  {data}")
    return data


print("1. Ring AllReduce with four GPUs and four parts")
start = [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]]
print(f"   start :  {start}")
result = ring_all_reduce(start)
print("  ", "PASS" if result == [[10] * 4] * 4 else "MISMATCH")

print("\n2. Ring or tree? (8 GPUs, a simple model: 5 us for each step, 50 GB/s)")
P, latency, bandwidth = 8, 5e-6, 50e9


def ring_time(size):                                # many steps, small parts
    return 2 * (P - 1) * (latency + size / P / bandwidth)


def tree_time(size):                                # few steps, always the complete data
    return 2 * math.log2(P) * (latency + size / bandwidth)


print(f"   {'size':>8s}  {'ring, 14 steps':>16s}  {'tree, 6 steps':>16s}   winner")
for name, size in (("1 KB", 1e3), ("100 KB", 1e5), ("1 MB", 1e6), ("100 MB", 1e8), ("1 GB", 1e9)):
    r, t = ring_time(size) * 1e3, tree_time(size) * 1e3
    print(f"   {name:>8s}  {r:13.3f} ms  {t:13.3f} ms   {'ring' if r < t else 'tree'}")
