"""Lecture 05, Demo 4: how a Mixture-of-Experts router picks experts.

Run: python 04_moe_router.py
"""
import numpy as np

TOP_K = 2


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def route(scores):
    probs = softmax(scores)
    chosen = np.argsort(-probs, kind="stable")[:TOP_K]
    weights = probs[chosen] / probs[chosen].sum()
    return probs, chosen, weights


scores = np.array([0.5, -0.2, 1.3, 0.8, -0.5, 0.9, 0.1, -1.0])
probs, chosen, weights = route(scores)

print("Router scores:   ", scores)
print("After softmax:   ", probs.round(2))
print("Chosen experts:  ", chosen)
print("Their weights:   ", weights.round(2))

# Eight tiny experts. Only the chosen two do any work.
rng = np.random.default_rng(0)
experts = [rng.normal(size=(4, 4)) for _ in range(8)]
token = np.array([1.0, 2.0, 3.0, 4.0])
output = sum(w * (token @ experts[e]) for e, w in zip(chosen, weights))
print("Output shape:    ", output.shape)

# A tiny change in the scores can pick a different expert
a = np.array([0.0, 0.0, 0.0, 0.3001, 0.0, 0.3000, 0.0, 0.0])
b = a + np.array([0, 0, 0, -0.0002, 0, 0, 0, 0])
print("Best expert before a tiny change:", route(a)[1][0])
print("Best expert after a tiny change: ", route(b)[1][0])
