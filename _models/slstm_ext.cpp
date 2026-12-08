#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>


#include "slstm.h"   

static inline void check_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// Python에서 호출할 함수
torch::Tensor slstm_forward(
    torch::Tensor R,        // 
    torch::Tensor b,        // [4H]
    torch::Tensor x_gates,  // [T,B,4H]
    torch::Tensor s,        // [T+1,B,H] (in/out)
    int64_t num_heads,
    int64_t hist_len,
    double decay_tau,
    bool training
) {
  check_cuda(R, "R");
  check_cuda(b, "b");
  check_cuda(x_gates, "x_gates");
  check_cuda(s, "s");

  auto stream = at::cuda::getDefaultCUDAStream();
  auto blas   = at::cuda::getDefaultCUDABlasHandle();

  const int T = (int)x_gates.size(0);
  const int B = (int)x_gates.size(1);
  const int H = (int)(x_gates.size(2) / 4);

  // tmp_Ry [B, 4H]
  auto tmp_Ry = torch::empty({B, 4*H}, x_gates.options());

  
  torch::Tensor g_r = torch::Tensor();
  torch::Tensor g_i = torch::Tensor();

  slstm::ForwardPass fp(
      training, B, H, (int)num_heads,
      blas, stream
  );

  int res = fp.Run(
      T,
      (const SLSTM_DTYPE_R*)R.data_ptr(),
      (const SLSTM_DTYPE_B*)b.data_ptr(),
      (const SLSTM_DTYPE_W*)x_gates.data_ptr(),
      /*x_mxx=*/nullptr,
      (SLSTM_DTYPE_S*)s.data_ptr(),
      /*g_r=*/training ? (SLSTM_DTYPE_G*)g_r.data_ptr() : nullptr,
      /*g_i=*/training ? (SLSTM_DTYPE_G*)g_i.data_ptr() : nullptr,
      (SLSTM_DTYPE_G*)tmp_Ry.data_ptr(),
      (int)hist_len,
      (float)decay_tau
  );

  TORCH_CHECK(res == 0, "slstm forward failed");

  // s[1:] => [T,B,H]
  return s.narrow(0, 1, T).contiguous();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &slstm_forward, "sLSTM forward (CUDA)");
}