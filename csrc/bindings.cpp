#include <torch/extension.h>

namespace nibblelinear {
torch::Tensor gemv_w4a16(torch::Tensor X, torch::Tensor Wq, torch::Tensor S, int64_t group_size,
                         int64_t version, int64_t splits_override, int64_t threads_override);
torch::Tensor gemm_w4a16(torch::Tensor X, torch::Tensor Wq, torch::Tensor S, int64_t group_size,
                         int64_t version);
torch::Tensor dequant_w4(torch::Tensor Wq, torch::Tensor S, int64_t group_size, bool fast);
}  // namespace nibblelinear

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv_w4a16", &nibblelinear::gemv_w4a16,
        "W4A16 matmul，decode 场景（M <= 8）；version 选择优化阶梯中的版本。",
        py::arg("X"), py::arg("Wq"), py::arg("S"), py::arg("group_size"), py::arg("version") = 4,
        py::arg("splits_override") = 0, py::arg("threads_override") = 0);
  m.def("gemm_w4a16", &nibblelinear::gemm_w4a16,
        "W4A16 matmul，prefill 场景。version 6 = wmma（默认），"
        "7 = mma.sync + ldmatrix。",
        py::arg("X"), py::arg("Wq"), py::arg("S"), py::arg("group_size"), py::arg("version") = 6);
  m.def("dequant_w4", &nibblelinear::dequant_w4, "将打包的 INT4 反量化为 fp16。", py::arg("Wq"),
        py::arg("S"), py::arg("group_size"), py::arg("fast") = true);
}
