"""Lecture 05, Demo 3: generate text with and without a KV cache.

A tiny decoder-only Transformer in NumPy. The weights are random, so the
text is nonsense. We only care about two things: do both versions give the
same tokens, and how much work does the cache save?

Run: python 03_kv_cache.py
"""
import time
import numpy as np

VOCAB, D, HEADS, LAYERS, CONTEXT = 95, 128, 4, 4, 128
HEAD_DIM = D // HEADS
rng = np.random.default_rng(42)


def weight(*shape):
    return rng.normal(0, 1 / np.sqrt(shape[0]), shape).astype(np.float32)


token_table = weight(VOCAB, D)
position_table = weight(CONTEXT, D)
blocks = [{name: weight(D, D) for name in ("Wq", "Wk", "Wv", "proj")}
          | {"up": weight(D, 4 * D), "down": weight(4 * D, D)}
          for _ in range(LAYERS)]
lm_head = weight(D, VOCAB)
kv_count = 0


def norm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)


def split_heads(x):
    return x.reshape(len(x), HEADS, HEAD_DIM).transpose(1, 0, 2)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def attention(x, w, cache):
    global kv_count
    kv_count += len(x)
    q = split_heads(x @ w["Wq"])
    k = split_heads(x @ w["Wk"])
    v = split_heads(x @ w["Wv"])

    if cache is not None:
        k = np.concatenate([cache[0], k], axis=1)
        v = np.concatenate([cache[1], v], axis=1)

    scores = q @ k.transpose(0, 2, 1) / HEAD_DIM ** 0.5
    new, total = scores.shape[1:]
    future = np.triu(np.ones((new, total), bool), k=total - new + 1)
    scores[:, future] = -np.inf

    out = softmax(scores) @ v
    out = out.transpose(1, 0, 2).reshape(len(x), D)
    return out @ w["proj"], (k, v)


def forward(tokens, cache=None):
    start = 0 if cache is None else cache[0][0].shape[1]
    positions = np.arange(start, start + len(tokens))
    x = token_table[tokens] + position_table[positions]

    new_cache = []
    for i, w in enumerate(blocks):
        out, kv = attention(norm(x), w, None if cache is None else cache[i])
        x = x + out
        x = x + np.maximum(0, norm(x) @ w["up"]) @ w["down"]
        new_cache.append(kv)
    return norm(x) @ lm_head, new_cache


def generate_without_cache(prompt, steps):
    tokens = list(prompt)
    for _ in range(steps):
        logits, _ = forward(tokens)
        tokens.append(int(np.argmax(logits[-1])))
    return tokens


def generate_with_cache(prompt, steps):
    tokens = list(prompt)

    # Prefill: the whole prompt at once
    logits, cache = forward(tokens)
    tokens.append(int(np.argmax(logits[-1])))

    # Decode: one new token at a time
    for _ in range(steps - 1):
        logits, cache = forward(tokens[-1:], cache)
        tokens.append(int(np.argmax(logits[-1])))
    return tokens, cache


def run(function, *args):
    global kv_count
    kv_count = 0
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start, kv_count // LAYERS


prompt = [ord(c) - 32 for c in "Once upon a time"]
steps = 100

slow, slow_time, slow_kv = run(generate_without_cache, prompt, steps)
(fast, cache), fast_time, fast_kv = run(generate_with_cache, prompt, steps)

print("Same tokens:", slow == fast)
print(f"Without cache: K and V calculated for {slow_kv} positions, {slow_time:.2f} s")
print(f"With cache:    K and V calculated for {fast_kv} positions, {fast_time:.2f} s")
print("Key cache, one layer [heads, tokens, head_dim]:", cache[0][0].shape)
size = sum(k.nbytes + v.nbytes for k, v in cache)
print(f"KV cache, all {LAYERS} layers: {size:,} bytes")
