#include <torch/extension.h>

torch::Tensor gemv_forward(torch::Tensor A, torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemv_forward", &gemv_forward, "Matrix-vector multiplication");
}
