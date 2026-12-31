import torch  # must come first, so the extension finds the PyTorch libraries
import custom_inference_extension as ext


def gemv(A, x):
    return ext.gemv_forward(A.contiguous(), x.contiguous())
