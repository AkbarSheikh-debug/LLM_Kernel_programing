# Lecture 12, Demo 8: tell PyTorch how to go backward
import torch

import matmul_cuda


class MatMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        return matmul_cuda.matmul(A, B)

    @staticmethod
    def backward(ctx, grad):
        A, B = ctx.saved_tensors
        grad_A = matmul_cuda.matmul(grad, B.T)   # the same rule as in Lecture 4
        grad_B = matmul_cuda.matmul(A.T, grad)
        return grad_A, grad_B


matmul = MatMul.apply
