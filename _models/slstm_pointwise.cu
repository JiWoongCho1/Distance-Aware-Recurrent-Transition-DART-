// Copyright (c) NXAI GmbH and its affiliates 2023
// Korbinian Poeppel

#include "util/cuda_error.h"
#include "util/inline_ops.cuh"
#include <cublas_v2.h>

#include "slstm.h"
#include "slstm_pointwise.cuh"

#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>

#ifndef SLSTM_NUM_GATES
#define SLSTM_NUM_GATES 4
#define SLSTM_GRADIENT_RECURRENT_CLIPVAL 0.
#define SLSTM_GRADIENT_RECURRENT_CLIPVAL_VALID false
#endif

static_assert(SLSTM_NUM_GATES == 4, "Gates must be 4");

namespace slstm {

template <bool Training>
    __global__ void SLSTMPointwiseForward(
    const int batch_dim, const int hidden_dim, const int num_heads,
    const SLSTM_DTYPE_G *x_gates,   // NEW name
    const SLSTM_DTYPE_G *x_mxx,
    const SLSTM_DTYPE_G *Ry, // Precomputed (Ry) vector
    const SLSTM_DTYPE_B *b,  // Bias for gates
    const SLSTM_DTYPE_S *s,  // Input  state
    const uint s_stride,
    SLSTM_DTYPE_S *s_out, // Output recurrent state
    const uint s_out_stride,
    SLSTM_DTYPE_G *g_r_out, // Output vector v (Wx + Ry + b) (only
                            // used if autoraining==true)
    SLSTM_DTYPE_G *g_i_out,
    const SLSTM_DTYPE_S* s_base,
    const int steps, const int t,
    const int hist_len, const float decay_tau,
    const void* gain_params_ptr,
    void* scratch_ptr
    ) {

  // We're in column-major order here, so increase x => increase row.
  const int row = blockDim.x * blockIdx.x + threadIdx.x; // hidden
  const int col = blockDim.y * blockIdx.y + threadIdx.y; // batch
  const int head_dim = hidden_dim / num_heads;
  const int head_idx = (blockDim.z * blockIdx.z + threadIdx.z) * head_dim;
  const int hid = head_idx + row;   
  if (row >= head_dim || col >= batch_dim)
    return;

  // Base index into the Wx and Ry matrices.
  const int gate_base =
    col * (hidden_dim * SLSTM_NUM_GATES) + hid;

  // Base index into the output matrix. autohis is different from `weight_idx`
  // because the number of rows are different between the two sets of matrices.
  const int out_base  = col * hidden_dim + row + head_idx;

  const int i_idx = gate_base + 0 * hidden_dim;
  const int f_idx = gate_base + 1 * hidden_dim;
  const int z_idx = gate_base + 2 * hidden_dim;
  const int o_idx = gate_base + 3 * hidden_dim;

  const auto c_cur = type2float(s[out_base + 1 * s_stride]);
  auto n_cur = type2float(s[out_base + 2 * s_stride]);
  const auto m_cur = type2float(s[out_base + 3 * s_stride]);

  const int bi = hid + 0 * hidden_dim;
  const int bf = hid + 1 * hidden_dim;
  const int bz = hid + 2 * hidden_dim;
  const int bo = hid + 3 * hidden_dim;

  const float iraw = type2float(x_gates[i_idx]) + type2float(Ry[i_idx]) + type2float(b[bi]);
  const float fraw = type2float(x_gates[f_idx]) + type2float(Ry[f_idx]) + type2float(b[bf]);
  const float zraw = type2float(x_gates[z_idx]) + type2float(Ry[z_idx]) + type2float(b[bz]);
  const float oraw = type2float(x_gates[o_idx]) + type2float(Ry[o_idx]) + type2float(b[bo]);

  const float logfplusm = add_g(logsigmoid_g(fraw), m_cur);
  const float zval = tanh_g(zraw);


  const float ogate = min_g(1.0f, sigmoid_g(oraw));

  float mxx_val = 0.0f;
  if (x_mxx != nullptr) {
    mxx_val = type2float(x_mxx[out_base]);  // [B,H] indexing
  }

  float m_new;
  if (eq_zero_g(n_cur)) {
    m_new = (x_mxx != nullptr) ? mxx_val : iraw;
  } else {
    m_new = max_g(iraw, logfplusm);
  }

  const float igate = min_g(1.0f, exp_g(sub_g(iraw, m_new)));
  const float fgate = min_g(1.0f, exp_g(sub_g(logfplusm, m_new)));

  if (Training) {
    g_r_out[i_idx] = float2type<SLSTM_DTYPE_G>(igate);
    g_r_out[f_idx] = float2type<SLSTM_DTYPE_G>(fraw);
    g_r_out[z_idx] = float2type<SLSTM_DTYPE_G>(zval);
    g_r_out[o_idx] = float2type<SLSTM_DTYPE_G>(ogate);
  }

  const float c_new = add_g(mul_g(fgate, c_cur), mul_g(igate, zval));
  const float n_new = add_g(mul_g(fgate, n_cur), igate);
  const float n_safe = max_g(n_new, 1e-6f);
  float y_new = mul_g(ogate, div_g(c_new, n_safe));

#if SLSTM_FORWARD_CLIPVAL_VALID
  y_new = clip_val_g(y_new,
                     neg_g((float)SLSTM_FORWARD_CLIPVAL),
                     (float)SLSTM_FORWARD_CLIPVAL);
#endif

  s_out[out_base + 0 * s_out_stride] = float2type<SLSTM_DTYPE_S>(y_new);
  s_out[out_base + 1 * s_out_stride] = float2type<SLSTM_DTYPE_S>(c_new);
  s_out[out_base + 2 * s_out_stride] = float2type<SLSTM_DTYPE_S>(n_new);
  s_out[out_base + 3 * s_out_stride] = float2type<SLSTM_DTYPE_S>(m_new);
}  


template <bool Training>
void LaunchSLSTMPointwiseForward(
    int batch_dim, int hidden_dim, int num_heads,
    const SLSTM_DTYPE_G *x_gates,
    const SLSTM_DTYPE_G *x_mxx,
    const SLSTM_DTYPE_G *Ry,
    const SLSTM_DTYPE_B *b,
    const SLSTM_DTYPE_S *s, unsigned int s_stride,
    SLSTM_DTYPE_S *s_out, unsigned int s_out_stride,
    SLSTM_DTYPE_G *g_r_out,
    SLSTM_DTYPE_G *g_i_out,
    const SLSTM_DTYPE_S* s_base,
    int steps, int t,
    int hist_len, float decay_tau,
    const void* gain_params_ptr,
    void* scratch_ptr,
    cudaStream_t stream
) {
  dim3 block(16, 16, 1);
  dim3 grid((hidden_dim/num_heads + block.x - 1)/block.x,
            (batch_dim + block.y - 1)/block.y,
            num_heads);

  SLSTMPointwiseForward<Training><<<grid, block, 0, stream>>>(
      batch_dim, hidden_dim, num_heads,
      x_gates, x_mxx, Ry, b,
      s, s_stride, s_out, s_out_stride,
      g_r_out, g_i_out,
      s_base, steps, t, hist_len, decay_tau,
      gain_params_ptr, scratch_ptr
  );
  auto launch_err = cudaPeekAtLastError();
  if (launch_err != cudaSuccess) {
    printf("[FWD] SLSTMPointwiseForward launch error: %s\n",
          cudaGetErrorString(launch_err));
  }

  cudaError_t sync_err = cudaStreamSynchronize(stream);
  if (sync_err != cudaSuccess) {
    printf("[FWD] stream sync error: %s\n", cudaGetErrorString(sync_err));
  }

  }
__global__ void SLSTMPointwiseBackward(
    const int batch_dim, const int hidden_dim, const int num_heads,
    const SLSTM_DTYPE_S *s, const uint s_stride, const SLSTM_DTYPE_G *g_r,
    const SLSTM_DTYPE_G *g_i,
    const SLSTM_DTYPE_B *b, // Bias for gates
    const SLSTM_DTYPE_S *s_new, const uint s_new_stride,
    const SLSTM_DTYPE_S *ds_new, const uint ds_new_stride,
    SLSTM_DTYPE_S *ds_inout, const uint ds_inout_stride,
    SLSTM_DTYPE_G *dg_r_out, SLSTM_DTYPE_G *dg_i_out, SLSTM_DTYPE_G *dg_b_out)
    {
    const int row = blockDim.x * blockIdx.x + threadIdx.x; // hidden
    const int col = blockDim.y * blockIdx.y + threadIdx.y; // batch
    const int head_dim = hidden_dim / num_heads;
    const int head_idx = (blockDim.z * blockIdx.z + threadIdx.z) * head_dim;

  if (row >= head_dim || col >= batch_dim)
    return;

  const int base_idx = col * hidden_dim + row + head_idx;
  auto dy_recurrent = type2float(ds_inout[base_idx + 0 * ds_inout_stride]);

#if (SLSTM_GRADIENT_RECURRENT_CLIPVAL_VALID)
  dy_recurrent =
      clip_val_g(dy_recurrent, neg_g((float)SLSTM_GRADIENT_RECURRENT_CLIPVAL),
                 (float)SLSTM_GRADIENT_RECURRENT_CLIPVAL);
#endif
  const auto dy_total =
      add_g(type2float(ds_new[base_idx + 0 * ds_new_stride]), dy_recurrent);
  auto dc_total = add_g(type2float(ds_new[base_idx + 1 * ds_new_stride]),
                        type2float(ds_inout[base_idx + 1 * ds_inout_stride]));
  auto dn_total = add_g(type2float(ds_new[base_idx + 2 * ds_new_stride]),
                        type2float(ds_inout[base_idx + 2 * ds_inout_stride]));

  const int stride4_base_idx =
      col * (hidden_dim * SLSTM_NUM_GATES) + row + SLSTM_NUM_GATES * head_idx;
  const int i_idx = stride4_base_idx + 0 * head_dim;
  const int f_idx = stride4_base_idx + 1 * head_dim;
  const int z_idx = stride4_base_idx + 2 * head_dim;
  const int o_idx = stride4_base_idx + 3 * head_dim;

  const auto igate = type2float(g_r[i_idx]);
  const auto fraw = type2float(g_r[f_idx]);
  const auto zval = type2float(g_r[z_idx]);
  const auto ogate = type2float(g_r[o_idx]);
  const auto c_loc = type2float(s[base_idx + 1 * s_stride]);
  const auto n_loc = type2float(s[base_idx + 2 * s_stride]);
  const auto m_loc = type2float(s[base_idx + 3 * s_stride]);
  const float zero = 0.;
  const float one = 1.;
  const auto y_new_loc = type2float(s_new[base_idx + 0 * s_new_stride]);
  const auto n_new_loc = type2float(s_new[base_idx + 2 * s_new_stride]);
  const auto m_new_loc = type2float(s_new[base_idx + 3 * s_new_stride]);
  

  const auto logfplusm = add_g(logsigmoid_g(fraw), m_loc);
  const auto fgate = min_g(one, exp_g(sub_g(logfplusm, m_new_loc)));
  const auto fsig = min_g(one, sigmoid_g(fraw));
  // const auto dy_inter = div_g(dy_total, n_new_loc);
  const float eps = 1e-6f;
  float n_val = (float)n_new_loc;
  float n_safe = copysignf(fmaxf(fabsf(n_val), eps), n_val);  // sign-preserving clamp
  const auto dy_inter = div_g(dy_total, n_safe);
  
  dc_total = add_g(dc_total, mul_g(dy_inter, ogate));
  dn_total = sub_g(dn_total, mul_g(dy_inter, y_new_loc));

  const auto dg_i = mul_g(igate, add_g(mul_g(zval, dc_total), dn_total));
  const auto dg_f =
      mul_g(mul_g(fgate, add_g(mul_g(dc_total, c_loc), mul_g(dn_total, n_loc))),
            sub_g(one, fsig));
  const auto dg_z = mul_g(mul_g(dc_total, igate), d_tanh_g(zval));
  const auto dg_o = mul_g(sub_g(one, ogate), mul_g(y_new_loc, dy_total));

  const auto dc_i = mul_g(fgate, dc_total);
  const auto dn_i = mul_g(fgate, dn_total);
  


  ds_inout[base_idx + 0 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(zero);
  ds_inout[base_idx + 1 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(dc_i);
  ds_inout[base_idx + 2 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(dn_i);
  ds_inout[base_idx + 3 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(zero);

  dg_i_out[i_idx] = float2type<SLSTM_DTYPE_G>(zero);
  dg_i_out[f_idx] = float2type<SLSTM_DTYPE_G>(zero);
  dg_i_out[z_idx] = float2type<SLSTM_DTYPE_G>(zero);
  dg_i_out[o_idx] = float2type<SLSTM_DTYPE_G>(zero);

  dg_b_out[i_idx] = float2type<SLSTM_DTYPE_G>(dg_i);
  dg_b_out[f_idx] = float2type<SLSTM_DTYPE_G>(dg_f);
  dg_b_out[z_idx] = float2type<SLSTM_DTYPE_G>(dg_z);
  dg_b_out[o_idx] = float2type<SLSTM_DTYPE_G>(dg_o);

  dg_r_out[i_idx] = float2type<SLSTM_DTYPE_G>(dg_i);
  dg_r_out[f_idx] = float2type<SLSTM_DTYPE_G>(dg_f);
  dg_r_out[z_idx] = float2type<SLSTM_DTYPE_G>(dg_z);
  dg_r_out[o_idx] = float2type<SLSTM_DTYPE_G>(dg_o);
}

template void LaunchSLSTMPointwiseForward<false>(
    int, int, int,
    const SLSTM_DTYPE_G*, const SLSTM_DTYPE_G*, const SLSTM_DTYPE_G*,
    const SLSTM_DTYPE_B*,
    const SLSTM_DTYPE_S*, uint,
    SLSTM_DTYPE_S*, uint,
    SLSTM_DTYPE_G*, SLSTM_DTYPE_G*,
    const SLSTM_DTYPE_S*,
    int, int, int, float,
    const void*, void*, cudaStream_t
);

template void LaunchSLSTMPointwiseForward<true>(
    int, int, int,
    const SLSTM_DTYPE_G*, const SLSTM_DTYPE_G*, const SLSTM_DTYPE_G*,
    const SLSTM_DTYPE_B*,
    const SLSTM_DTYPE_S*, uint,
    SLSTM_DTYPE_S*, uint,
    SLSTM_DTYPE_G*, SLSTM_DTYPE_G*,
    const SLSTM_DTYPE_S*,
    int, int, int, float,
    const void*, void*, cudaStream_t
);

}
// namespace slstm