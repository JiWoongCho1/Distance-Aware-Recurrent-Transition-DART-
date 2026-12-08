// Copyright (c) NXAI GmbH and its affiliates 2023
// Korbinian Poeppel

// Adapted from the haste library
//
// See:
// Copyright 2020 LMNT, Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================
#ifndef NOMINMAX
#define NOMINMAX
#endif

#ifdef __CUDACC__
#include "util/inline_ops.cuh"
#include "slstm_pointwise.cuh"
#endif

#include <cuda_runtime.h>
#include "util/blas.h"
#include "util/cuda_error.h"
#include "slstm.h"
// #include "slstm_pointwise.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <c10/util/typeid.h>
#include <type_traits>
#include <vector>
#include <ATen/cuda/CUDAContext.h>
#include <iostream> 

#include "util/support.h"

#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

namespace {

using slstm::BackwardPass;
using slstm::BackwardPassCut;
using slstm::ForwardPass;

using torch::Tensor;

class sLSTMFunc {
private:
  ForwardPass fw;
  BackwardPass bw;
  BackwardPassCut bwc;

public:
  sLSTMFunc(const bool training, const int batch_size, const int hidden_size,
            const int num_heads)
      : fw(training, batch_size, hidden_size, num_heads, 0, 0),
        bw(batch_size, hidden_size, num_heads, 0, 0),
        bwc(batch_size, hidden_size, num_heads, 0, 0) {}

  std::vector<Tensor> forward(
    const bool training,
    Tensor x_gates,      // [T,B,4H]
    Tensor x_mxx,        // [T,B,H] 
    Tensor s0,           // [NUM_STATES,B,H] or [NUM_STATES,B,H] 
    Tensor R,            // recurrent kernel
    Tensor bias,         // bias
    int64_t hist_len,
    double decay_tau
){
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.dim() == 1 || (bias.dim()==2 && bias.size(0)==1),
                "bias should be 1D (4H,) or (1,4H). Got sizes=", bias.sizes());
    const auto time_steps = x_gates.size(0);
    const auto batch_size = x_gates.size(1);
    
    const auto num_heads = R.size(0);
    const auto head_dim = R.size(2);
    const auto hidden_size = head_dim * num_heads;

    TORCH_CHECK(s0.dim() == 3, "s0 must be 3D [NUM_STATES, B, H]");
    TORCH_CHECK(s0.size(0) == SLSTM_NUM_STATES, "s0[0] must be NUM_STATES");
    TORCH_CHECK(s0.size(1) == batch_size, "s0[1] must be B (batch_size)");
    TORCH_CHECK(s0.size(2) == hidden_size, "s0[2] must be H (hidden_size)");
    TORCH_CHECK(R.size(1) == SLSTM_NUM_GATES * head_dim, "R must be [num_heads, 4*head_dim, head_dim]");


    constexpr c10::ScalarType dtypeW = c10::CppTypeToScalarType<SLSTM_DTYPE_W>::value;
    constexpr c10::ScalarType dtypeS = c10::CppTypeToScalarType<SLSTM_DTYPE_S>::value;
    constexpr c10::ScalarType dtypeR = c10::CppTypeToScalarType<SLSTM_DTYPE_R>::value;
    constexpr c10::ScalarType dtypeB = c10::CppTypeToScalarType<SLSTM_DTYPE_B>::value;
    constexpr c10::ScalarType dtypeG = c10::CppTypeToScalarType<SLSTM_DTYPE_G>::value;


    CHECK_INPUT(x_gates);
    CHECK_INPUT(x_mxx);
    CHECK_INPUT(s0);
    CHECK_INPUT(R);
    CHECK_INPUT(bias);

    TORCH_CHECK(x_gates.scalar_type() == dtypeW, "Bad x_gates type");
    TORCH_CHECK(x_mxx.scalar_type()   == dtypeW, "Bad x_mxx type");
    TORCH_CHECK(s0.scalar_type()      == dtypeS, "Bad s0 type");
    TORCH_CHECK(R.scalar_type()       == dtypeR, "Bad R type");
    TORCH_CHECK(bias.scalar_type()    == dtypeB, "Bad bias type");


    const auto options = x_gates.options();
    const at::cuda::CUDAGuard guard(options.device_index());
    int res = 1;
    Tensor states_raw = torch::empty(
        {SLSTM_NUM_STATES, time_steps + 1, batch_size, hidden_size},
        options.dtype(dtypeS)
    );
    std::cout << "[DBG] time_steps=" << time_steps
          << " batch_size=" << batch_size
          << " hidden_size=" << hidden_size
          << " num_states=" << SLSTM_NUM_STATES
          << std::endl;

    std::cout << "[DBG] states sizes = " << states_raw.sizes() << std::endl;
    std::cout << "[DBG] s0 sizes = " << s0.sizes() << std::endl;

    
    std::cout << "[DBG] states.select(0,0) sizes = " << states_raw.select(0,0).sizes() << std::endl;
    std::cout << "[DBG] states.select(1,0) sizes = " << states_raw.select(1,0).sizes() << std::endl;
    states_raw.zero_();
    states_raw.select(1, 0).copy_(s0);

    Tensor gate_cache_r = torch::empty(
    {time_steps, batch_size, hidden_size * SLSTM_NUM_GATES},
    options.dtype(dtypeG)
    );

    Tensor gate_cache_i = torch::zeros(
        {time_steps, batch_size, hidden_size * SLSTM_NUM_GATES},
        options.dtype(dtypeG)
    );

    // cudaDeviceSynchronize();

    // auto t0_before = states.select(1, 0);
    // auto before_min = t0_before.min().item<double>();
    // auto before_max = t0_before.max().item<double>();
    // std::cout << "[DBG] t0 BEFORE Run min/max: " << before_min << " / " << before_max << std::endl;

    // cudaDeviceSynchronize();

    fw.Set(training, batch_size, hidden_size, num_heads,
       at::cuda::getCurrentCUDABlasHandle(),
       at::cuda::getCurrentCUDAStream());
    Tensor tmp_Ry = torch::empty(
    {batch_size, hidden_size * SLSTM_NUM_GATES},
    options.dtype(dtypeG)
    );
    

    res = fw.Run(
        (int)time_steps,
        R.data_ptr<SLSTM_DTYPE_R>(),
        bias.data_ptr<SLSTM_DTYPE_B>(),
        x_gates.data_ptr<SLSTM_DTYPE_W>(),
        x_mxx.data_ptr<SLSTM_DTYPE_W>(),
        states_raw.data_ptr<SLSTM_DTYPE_S>(),
        gate_cache_r.data_ptr<SLSTM_DTYPE_G>(),
        gate_cache_i.data_ptr<SLSTM_DTYPE_G>(),
        tmp_Ry.data_ptr<SLSTM_DTYPE_G>(),
        (int)hist_len,
        (float)decay_tau
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    // cudaDeviceSynchronize();

    // TORCH_CHECK(max_diff0 <= 0.0,
    //     "Kernel overwrote states[:,0]! max abs diff = ", max_diff0);
    // // change for hin version
    if (res != 0) {
      TORCH_CHECK(0, "Errors during CUDA kernel calls forward.");
    }
    return {states_raw, gate_cache_r, gate_cache_i};
  }

  std::vector<Tensor> backward(
    Tensor recurrent_kernel_t, Tensor bias, Tensor s,
    Tensor gate_cache_r, Tensor gate_cache_i,
    Tensor ds_new,  Tensor x_mxx 
) {
  const auto time_steps = gate_cache_r.size(0);
  const auto batch_size = gate_cache_r.size(1);
  const auto gatesH     = gate_cache_r.size(2);  // 4H

  const auto num_heads  = recurrent_kernel_t.size(0);
  const auto head_dim   = recurrent_kernel_t.size(2);
  const auto hidden_size = head_dim * num_heads;

  TORCH_CHECK(gatesH == hidden_size * SLSTM_NUM_GATES,
              "gate_cache_r last dim must be 4H. Got ", gatesH, " expected ", hidden_size * SLSTM_NUM_GATES);

  CHECK_INPUT(recurrent_kernel_t);
  CHECK_INPUT(bias);
  CHECK_INPUT(s);
  CHECK_INPUT(gate_cache_r);
  CHECK_INPUT(gate_cache_i);
  CHECK_INPUT(ds_new);

  constexpr c10::ScalarType dtypeS = c10::CppTypeToScalarType<SLSTM_DTYPE_S>::value;
  constexpr c10::ScalarType dtypeG = c10::CppTypeToScalarType<SLSTM_DTYPE_G>::value;
  constexpr c10::ScalarType dtypeR = c10::CppTypeToScalarType<SLSTM_DTYPE_R>::value;
  constexpr c10::ScalarType dtypeB = c10::CppTypeToScalarType<SLSTM_DTYPE_B>::value;
  constexpr c10::ScalarType dtypeW = c10::CppTypeToScalarType<SLSTM_DTYPE_W>::value; // 

  TORCH_CHECK(ds_new.scalar_type() == dtypeS, "Bad ds_new type");
  TORCH_CHECK(s.scalar_type()      == dtypeS, "Bad state type");
  TORCH_CHECK(gate_cache_i.scalar_type() == dtypeG, "Bad gate_i type");
  TORCH_CHECK(gate_cache_r.scalar_type() == dtypeG, "Bad gate_r type");
  TORCH_CHECK(recurrent_kernel_t.scalar_type() == dtypeR, "Bad R type");
  TORCH_CHECK(bias.scalar_type() == dtypeB, "Bad bias type");

  const auto options = recurrent_kernel_t.options();
  const at::cuda::CUDAGuard guard(options.device_index());

  Tensor dR = torch::full(
      {num_heads, SLSTM_NUM_GATES * head_dim, head_dim},
      std::numeric_limits<float>::quiet_NaN(),
      options
  );
  Tensor db = torch::zeros_like(bias);
  Tensor ds = torch::zeros({SLSTM_NUM_STATES, batch_size, hidden_size},
                           options.dtype(dtypeS));

  bw.Set((int)batch_size, (int)hidden_size, (int)num_heads,
         at::cuda::getCurrentCUDABlasHandle(),
         at::cuda::getCurrentCUDAStream());

  Tensor g_r_out = torch::empty_like(gate_cache_r);  // [T,B,4H]
  Tensor g_i_out = torch::empty_like(gate_cache_i);  // [T,B,4H]
  Tensor g_b_out = torch::empty_like(gate_cache_r);  // [T,B,4H]
  auto x_mxx = torch::zeros_like(x_mxx);

  int res = bw.Run(
      (int)time_steps,
      recurrent_kernel_t.data_ptr<SLSTM_DTYPE_R>(),
      bias.data_ptr<SLSTM_DTYPE_B>(),
      s.data_ptr<SLSTM_DTYPE_S>(),
      gate_cache_r.data_ptr<SLSTM_DTYPE_G>(),
      gate_cache_i.data_ptr<SLSTM_DTYPE_G>(),
      ds_new.data_ptr<SLSTM_DTYPE_S>(),
      x_mxx.data_ptr<SLSTM_DTYPE_W>(),
      dx_mxx.data_ptr<SLSTM_DTYPE_W>(),
      dR.data_ptr<SLSTM_DTYPE_R>(),
      db.data_ptr<SLSTM_DTYPE_B>(),
      ds.data_ptr<SLSTM_DTYPE_S>(),
      g_r_out.data_ptr<SLSTM_DTYPE_G>(),
      g_i_out.data_ptr<SLSTM_DTYPE_G>(),
      g_b_out.data_ptr<SLSTM_DTYPE_G>()
  );
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  TORCH_CHECK(res == 0, "Errors during CUDA kernel calls backward.");

  
  Tensor g_mxx = torch::zeros({time_steps, batch_size, hidden_size},
                             options.dtype(dtypeW));

#if SLSTM_SIMPLE_AGG
  return {g_r_out, g_mxx, ds, dR, db};
#else
  return {g_i_out, g_mxx, ds, dR, db};
#endif
}

  std::vector<Tensor> backward_cut(
    Tensor R_t,
    Tensor b,
    Tensor s,
    Tensor ds_new,
    Tensor gate_cache_r,
    Tensor gate_cache_i,
    Tensor /*g_r_in*/,
    Tensor /*g_i_in*/
) {
  const int steps      = (int)gate_cache_r.size(0);
  const int batch_size = (int)gate_cache_r.size(1);
  const int gatesH     = (int)gate_cache_r.size(2);      // 4H
  const int hidden_size = gatesH / SLSTM_NUM_GATES;      // H
  const int num_heads = (int)R_t.size(0);
  const int head_dim  = (int)R_t.size(2);
  const int BH = batch_size * hidden_size;

  CHECK_INPUT(R_t);
  CHECK_INPUT(b);
  CHECK_INPUT(s);
  CHECK_INPUT(ds_new);
  CHECK_INPUT(gate_cache_r);
  CHECK_INPUT(gate_cache_i);

  constexpr c10::ScalarType dtypeS = c10::CppTypeToScalarType<SLSTM_DTYPE_S>::value;
  constexpr c10::ScalarType dtypeG = c10::CppTypeToScalarType<SLSTM_DTYPE_G>::value;
  constexpr c10::ScalarType dtypeR = c10::CppTypeToScalarType<SLSTM_DTYPE_R>::value;
  constexpr c10::ScalarType dtypeB = c10::CppTypeToScalarType<SLSTM_DTYPE_B>::value;
  constexpr c10::ScalarType dtypeW = c10::CppTypeToScalarType<SLSTM_DTYPE_W>::value; // 

  TORCH_CHECK(ds_new.scalar_type() == dtypeS, "Bad ds_new type");
  TORCH_CHECK(s.scalar_type()      == dtypeS, "Bad state type");
  TORCH_CHECK(gate_cache_i.scalar_type() == dtypeG, "Bad gate_i type");
  TORCH_CHECK(gate_cache_r.scalar_type() == dtypeG, "Bad gate_r type");
  TORCH_CHECK(R_t.scalar_type() == dtypeR, "Bad R_t type");
  TORCH_CHECK(b.scalar_type()   == dtypeB, "Bad b type");

  const auto options = R_t.options();
  const at::cuda::CUDAGuard guard(options.device_index());

  Tensor db = torch::zeros_like(b);
  Tensor dR = torch::zeros_like(R_t);


  Tensor ds = torch::zeros({SLSTM_NUM_STATES, batch_size, hidden_size}, options.dtype(dtypeS));

  Tensor g_r_out    = torch::empty_like(gate_cache_r);
  Tensor g_i_out    = torch::empty_like(gate_cache_i);
  Tensor g_bias_out = torch::empty_like(gate_cache_r);

  const SLSTM_DTYPE_G* gate_cache_r_ptr =
      (const SLSTM_DTYPE_G*)gate_cache_r.data_ptr<float>();
  const SLSTM_DTYPE_G* gate_cache_i_ptr =
      (const SLSTM_DTYPE_G*)gate_cache_i.data_ptr<float>();

  bwc.Set(batch_size, hidden_size, num_heads,
          at::cuda::getCurrentCUDABlasHandle(),
          at::cuda::getCurrentCUDAStream());

  Tensor x_mxx = torch::zeros({steps, batch_size, hidden_size}, options.dtype(dtypeW));
  Tensor dx_mxx = torch::zeros_like(x_mxx);
  
  auto s0_tbh      = s.select(0, 0).contiguous();        // (T+1,B,H)
  auto ds0_new_tbh = ds_new.select(0, 0).contiguous();   // (T+1,B,H)
  auto ds0_flat    = ds.select(0, 0).contiguous().view({-1}); // (BH)

  int res = bwc.Run(
    steps,
    (const SLSTM_DTYPE_R*)R_t.data_ptr<float>(),
    (const SLSTM_DTYPE_B*)b.data_ptr<float>(),
    (const SLSTM_DTYPE_S*)s0_tbh.data_ptr<float>(),
    (const SLSTM_DTYPE_S*)ds0_new_tbh.data_ptr<float>(),
    (const SLSTM_DTYPE_W*)x_mxx.data_ptr<float>(),
    (SLSTM_DTYPE_W*)dx_mxx.data_ptr<float>(),
    gate_cache_r_ptr,
    gate_cache_i_ptr,
    (SLSTM_DTYPE_R*)dR.data_ptr<float>(),
    (const SLSTM_DTYPE_B*)db.data_ptr<float>(),
    (SLSTM_DTYPE_S*)ds0_flat.data_ptr<float>(),
    (SLSTM_DTYPE_G*)g_r_out.data_ptr<float>(),
    (SLSTM_DTYPE_G*)g_i_out.data_ptr<float>(),
    (SLSTM_DTYPE_G*)g_bias_out.data_ptr<float>()
);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(res == 0, "Errors during CUDA kernel calls backward cut.");

  
  // Tensor g_mxx = torch::zeros({steps, batch_size, hidden_size}, options.dtype(dtypeW));

#if SLSTM_SIMPLE_AGG
  return {g_r_out, dx_mxx, ds, dR, db};
#else
  return {g_i_out, dx_mxx, ds, dR, db};
#endif
}
};
} // anonymous namespace

// PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { PARAMETRIC_DEFINITIONS }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::class_<sLSTMFunc>(m, "sLSTMFunc")
      .def(pybind11::init<const bool, const int, const int, const int>())
      .def("forward", &sLSTMFunc::forward)
      .def("backward", &sLSTMFunc::backward)
      .def("backward_cut", &sLSTMFunc::backward_cut);
}