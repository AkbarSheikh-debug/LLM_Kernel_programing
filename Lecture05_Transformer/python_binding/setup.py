from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="lecture05_gemv",
    py_modules=["gemv"],
    ext_modules=[
        CUDAExtension(
            name="custom_inference_extension",
            sources=["binding.cpp", "gemv_fwd.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
