// Lecture 12, Demo 7: the bridge between Python and our CUDA function
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <climits>
#include <stdexcept>

namespace py = pybind11;

void vector_add_cuda(const float* a, const float* b, float* c, int n);

// A float32 array without gaps. pybind11 converts other arrays for us.
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

FloatArray vector_add(FloatArray a, FloatArray b) {
    if (a.ndim() != 1 || b.ndim() != 1)
        throw std::runtime_error("The arrays must have one dimension");
    if (a.size() != b.size())
        throw std::runtime_error("The arrays must have the same size");
    if (a.size() > INT_MAX)
        throw std::runtime_error("The arrays are too big for this demo");

    FloatArray c(a.size());
    if (a.size() > 0)
        vector_add_cuda(a.data(), b.data(), c.mutable_data(), (int)a.size());
    return c;
}

PYBIND11_MODULE(vector_add_ext, m) {
    m.doc() = "Our first CUDA module for Python";
    m.def("vector_add", &vector_add, "Add two NumPy arrays on the GPU");
}
