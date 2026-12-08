// Copyright (c) NXAI GmbH and its affiliates 2023
// Korbinian Poeppel

#pragma once

#include "slstm.h"

namespace slstm {

template <bool Training>
__global__ void SLSTMPointwiseForward(
    const int batch_dim, const int hidden_dim, const int num_heads,
    const SLSTM_DTYPE_G *x_gates,   // [B,4H]
    const SLSTM_DTYPE_G *x_mxx, 
    const SLSTM_DTYPE_G *Ry,
    const SLSTM_DTYPE_B *b,
    const SLSTM_DTYPE_S *s, const uint s_stride,
    SLSTM_DTYPE_S *s_out, const uint s_out_stride,
    SLSTM_DTYPE_G *g_r_out,
    SLSTM_DTYPE_G *g_i_out,
    const SLSTM_DTYPE_S* s_base,
    const int steps, const int t,
    const int hist_len, const float decay_tau,
    const void* gain_params_ptr,
    void* scratch_ptr
);

__global__ void SLSTMPointwiseBackward(
    const int batch_dim, const int hidden_dim, const int num_heads,
    const SLSTM_DTYPE_S *s, const uint s_stride, const SLSTM_DTYPE_G *g_r,
    const SLSTM_DTYPE_G *g_i,
    const SLSTM_DTYPE_B *b,
    const SLSTM_DTYPE_S *s_new, const uint s_new_stride,
    const SLSTM_DTYPE_S *ds_new, const uint ds_new_stride,
    SLSTM_DTYPE_S *ds_inout, const uint ds_inout_stride,
    SLSTM_DTYPE_G *dg_r_out, SLSTM_DTYPE_G *dg_i_out, SLSTM_DTYPE_G *dg_b_out,
    const SLSTM_DTYPE_G *x_mxx,          
    SLSTM_DTYPE_G *dx_mxx_out
    );

    
template <bool Training>
void LaunchSLSTMPointwiseForward(
    int batch_dim, int hidden_dim, int num_heads,
    const SLSTM_DTYPE_G *x_gates,
    const SLSTM_DTYPE_G *x_mxx,
    const SLSTM_DTYPE_G *Ry,
    const SLSTM_DTYPE_B *b,
    const SLSTM_DTYPE_S *s, uint s_stride,
    SLSTM_DTYPE_S *s_out, uint s_out_stride,
    SLSTM_DTYPE_G *g_r_out,
    SLSTM_DTYPE_G *g_i_out,
    const SLSTM_DTYPE_S* s_base,
    int steps, int t,
    int hist_len, float decay_tau,
    const void* gain_params_ptr,
    void* scratch_ptr,
    cudaStream_t stream
);
} // namespace slstm