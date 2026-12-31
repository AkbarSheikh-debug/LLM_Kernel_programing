# Lecture 12, Demo 7: build the Python module with nvcc
# Run: python -m pip install numpy pybind11
#      python build.py
#      python test.py
import os
import subprocess
import sys
import sysconfig

import pybind11

name = "vector_add_ext" + sysconfig.get_config_var("EXT_SUFFIX")
command = [
    "nvcc", "-O3", "-std=c++17", "-shared",
    "-I" + pybind11.get_include(),
    "-I" + sysconfig.get_path("include"),
    "vector_add.cu", "binding.cpp", "-o", name,
]
if sys.platform == "win32":
    command += ["-Xcompiler", "/MD", "-L" + os.path.join(sys.base_prefix, "libs")]
else:
    command += ["-Xcompiler", "-fPIC"]

print(" ".join(command))
subprocess.run(command, check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
print("Done:", name)
