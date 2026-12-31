# Lecture 12, Demo 8: build the PyTorch extension
# Run: python setup.py build_ext --inplace
#      python test.py
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="matmul_cuda",
    ext_modules=[
        CUDAExtension(
            name="matmul_cuda",
            sources=["binding.cpp", "matmul.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
