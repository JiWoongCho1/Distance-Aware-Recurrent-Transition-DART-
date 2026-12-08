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

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <vector>

#include "util/blas.h"
#include "util/cuda_error.h"
#include "util/inline_ops.cuh"
#include "slstm.h"
#include "slstm_pointwise.cuh"

#define CEIL_DIV(a, b) (((a) + (b)-1) / (b))

#define MAX_THREADS_PER_BLOCK 512
#ifndef CUBLAS_CHECK
#define CUBLAS_CHECK(expr)                                                     \
  do {                                                                         \
    cublasStatus_t _st = (expr);                                               \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                        \
      printf("[CUBLAS] error %d at %s:%d\n", (int)_st, __FILE__, __LINE__);     \
      return 1;                                                                \
    }                                                                          \
  } while (0)
#endif

namespace {
__global__ void CheckFiniteKernel(const float* x, size_t n, int* out_has_nan) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    if (!isfinite(v)) atomicExch(out_has_nan, 1);
  }
}
  
uint round_to_power2(uint x) {
  uint pow2 = 1;
  while (x > 1) {
    x >>= 1;
    pow2 <<= 1;
  }
  return pow2;
}

uint _min(uint a, uint b) { return (a > b) ? b : a; }
uint _max(uint a, uint b) { return (a < b) ? b : a; }

__global__ void gradientBiasAggregationKernel(
    const uint hidden_size, const uint batch_size, const uint num_heads,
    const uint steps, const uint num_gates_i, const uint num_gates_t,
    const SLSTM_DTYPE_G *gate_gradients_i,
    const SLSTM_DTYPE_G *gate_gradients_bias_only, SLSTM_DTYPE_B *db) {
  uint idx = threadIdx.x + blockDim.x * blockIdx.x;
  uint head_dim = hidden_size / num_heads;
  uint head_idx = idx / (head_dim * SLSTM_NUM_GATES);
  uint subhead_idx = idx % (head_dim * SLSTM_NUM_GATES);
  uint gate_idx = subhead_idx / head_dim;
  uint headint_idx = idx % head_dim;

  // if ((threadIdx.x == 0) && (blockIdx.x == 0)) {
  //   printf("Called kernel\n");
  // }

  if (idx < SLSTM_NUM_GATES * hidden_size) {

    if (gate_idx < SLSTM_NUM_GATES) {
      float res = 0.;
      for (uint t = 0; t < steps; t++) {
        for (uint b = 0; b < batch_size; b++) {
          res = add_g(
              res, type2float<SLSTM_DTYPE_G>(
                       gate_gradients_i[(t * batch_size + b) * hidden_size *
                                            SLSTM_NUM_GATES +
                                        SLSTM_NUM_GATES * head_dim * head_idx +
                                        gate_idx * head_dim + headint_idx]));
        }
      }
      // if (head_idx == 1) {
      //   printf("Hdidx: %d, %d, %d, %d, %d, %f\n", head_idx, subhead_idx,
      //          gate_idx, headint_idx, SLSTM_NUM_GATES, res);
      // }
      atomicAdd(db + head_idx * head_dim * SLSTM_NUM_GATES +
                    gate_idx * head_dim + headint_idx,
                float2type<SLSTM_DTYPE_B>(res));
    } else if (gate_idx < SLSTM_NUM_GATES) {
      float res = 0.;
      for (uint t = 0; t < steps; t++) {
        for (uint b = 0; b < batch_size; b++) {
          res = add_g(
              res,
              type2float<SLSTM_DTYPE_G>(
                  gate_gradients_bias_only
                      [((t * batch_size + b) * hidden_size +
                        head_dim * head_idx) *
                           (SLSTM_NUM_GATES - SLSTM_NUM_GATES) +
                       (gate_idx - SLSTM_NUM_GATES) * head_dim + headint_idx]));
        }
      }
      atomicAdd(db + head_idx * head_dim * SLSTM_NUM_GATES +
                    gate_idx * head_dim + headint_idx,
                float2type<SLSTM_DTYPE_B>(res));
    }
  }
}
} // namespace

#define _NUM_BLAS_STREAMS 1
// #define DBG_DISABLE_GEMM_DR 1
// #define DBG_DISABLE_BIAS_DB 1

namespace slstm {

struct BackwardPassCut::private_data {
  int batch_size;
  int hidden_size;
  int num_heads;
  cublasHandle_t main_blas_handle;
  cudaStream_t main_stream;
  // event/stream/handle 0 is used for the inner loop, others are used for outer
  // mm's
  cudaStream_t stream_b[_NUM_BLAS_STREAMS];
  cudaEvent_t event_b[_NUM_BLAS_STREAMS];
  cublasHandle_t blas_handle_R;
  cudaStream_t stream_R;
  cudaEvent_t event_R;
  cudaDeviceProp deviceProperties;
};

BackwardPassCut::BackwardPassCut(const int batch_size, const int hidden_size,
                                 const int num_heads,
                                 const cublasHandle_t &blas_handle,
                                 const cudaStream_t &stream)
    : data_(new private_data) {
  const SLSTM_DTYPE_R alpha = scalar_one<SLSTM_DTYPE_R>();
  data_->batch_size = batch_size;
  data_->hidden_size = hidden_size;
  data_->num_heads = num_heads;
  data_->main_blas_handle = blas_handle;
  data_->main_stream = stream;

  for (int i = 0; i < _NUM_BLAS_STREAMS; i++) {
    cudaStreamCreate(&data_->stream_b[i]);
    cudaEventCreateWithFlags(&data_->event_b[i], cudaEventDisableTiming);
  }
  cublasCreate(&data_->blas_handle_R);
  cudaStreamCreate(&data_->stream_R);
  cudaEventCreateWithFlags(&data_->event_R, cudaEventDisableTiming);
  cublasSetStream(data_->blas_handle_R, data_->stream_R);
}

BackwardPassCut::~BackwardPassCut() {
  for (int i = 0; i < _NUM_BLAS_STREAMS; i++) {
    cudaStreamSynchronize(data_->stream_b[i]);
    cudaEventDestroy(data_->event_b[i]);
    cudaStreamDestroy(data_->stream_b[i]);
  }
  cudaStreamSynchronize(data_->stream_R);
  cublasDestroy(data_->blas_handle_R);
  cudaEventDestroy(data_->event_R);
  cudaStreamDestroy(data_->stream_R);
  delete data_;
}

void BackwardPassCut::Set(const int batch_size, const int hidden_size,
                          const int num_heads,
                          const cublasHandle_t &blas_handle,
                          const cudaStream_t &stream) {
  data_->batch_size = batch_size;
  data_->hidden_size = hidden_size;
  data_->main_blas_handle = blas_handle;
  data_->main_stream = stream;
}

int BackwardPassCut::Iterate(const cudaStream_t &stream,
                             const SLSTM_DTYPE_R *R_t,    // [H*4,H]
                             const SLSTM_DTYPE_B *b,      // [H*4]
                             const SLSTM_DTYPE_S *s,      // [N,H]
                             const SLSTM_DTYPE_S *s_new,  // [N,H]
                             const SLSTM_DTYPE_S *ds_new, // [N,H]
                             const SLSTM_DTYPE_G *gate_cache_r, //  [N,H*4] (or [steps,B,H*4])
                             const SLSTM_DTYPE_G *gate_cache_i, // 
                             SLSTM_DTYPE_R *dR,           // [H,H*4]
                             SLSTM_DTYPE_B *db,           // [H*4]
                             SLSTM_DTYPE_S *ds,           // [N,H]
                             SLSTM_DTYPE_G *g_r,          // [N,H*4] (output buffer)
                             SLSTM_DTYPE_G *g_i,          // (output buffer)
                             SLSTM_DTYPE_G *g_b) { // [N]
  printf("[PATH] BackwardPassCut::Iterate\n");
  const SLSTM_DTYPE_R alpha = scalar_one<SLSTM_DTYPE_R>();
  const SLSTM_DTYPE_R beta_sum = scalar_one<SLSTM_DTYPE_R>(); // accumulate
  const SLSTM_DTYPE_R beta_assign = scalar_zero<SLSTM_DTYPE_R>();

  const blas<void>::set_pointer_mode scoped1(data_->main_blas_handle);

  int res = 0;
  const int batch_size = data_->batch_size;
  const int hidden_size = data_->hidden_size;
  const int num_heads = data_->num_heads;
  const uint head_dim = hidden_size / num_heads;

  const cublasHandle_t blas_handle   = data_->main_blas_handle;
  cudaStream_t *stream_b             = data_->stream_b;
  cudaStream_t stream_R              = data_->stream_R;
  const cublasHandle_t blas_handle_R = data_->blas_handle_R;

  cudaEvent_t event_R = data_->event_R;
  cudaEvent_t *event_b = data_->event_b;

  const cudaEvent_t event = data_->event_b[0];

  cudaStream_t save_stream;
  cublasGetStream(blas_handle, &save_stream);

  // Make sure inputs are ready before using them.
  if (stream) {
    cudaEventRecord(event, stream);
    cudaStreamWaitEvent(stream_R, event, 0);
  }

  const uint BH = batch_size * hidden_size;

  const size_t dR_elems =
      (size_t)num_heads * (size_t)head_dim * (size_t)SLSTM_NUM_GATES * (size_t)head_dim;
  const size_t db_elems =
      (size_t)hidden_size * (size_t)SLSTM_NUM_GATES;

  // 1) zero init
  cudaError_t e1 = cudaMemsetAsync(dR, 0, dR_elems * sizeof(SLSTM_DTYPE_R), stream_R);
  cudaError_t e2 = cudaMemsetAsync(db, 0, db_elems * sizeof(SLSTM_DTYPE_B), stream_b[0]);
  if (e1 != cudaSuccess || e2 != cudaSuccess) {
    fprintf(stderr, "[Iterate] cudaMemsetAsync failed: dR=%s db=%s\n",
            cudaGetErrorString(e1), cudaGetErrorString(e2));
    return 1;
  }

  // 2) pointwise backward (produces g_r/g_i/g_b and updates ds)
  IterateInternal(R_t, b,
                s, BH,
                s_new, BH,
                ds_new, BH,
                ds, BH,
                gate_cache_r, gate_cache_i,
                g_r, g_i, g_b);

  // Wait for pointwise ops to complete before matmuls
  for (uint i = 0; i < _NUM_BLAS_STREAMS; i++) {
    cudaStreamWaitEvent(stream_b[i], event_R, 0);
  }

  // 3) gemm for dR
  cublasSetStream(blas_handle_R, stream_R);
  cublasSetPointerMode(blas_handle_R, CUBLAS_POINTER_MODE_HOST);

  cublasPointerMode_t pm;
  cublasGetPointerMode(blas_handle_R, &pm);
  printf("[DBG] (Iterate PRE gemm) blas_handle_R pointer_mode=%s\n",
         (pm == CUBLAS_POINTER_MODE_HOST ? "HOST" : "DEVICE"));

  // NOTE: uses g_r and s
  CUBLAS_CHECK(blas<SLSTM_DTYPE_R>::gemmsb(
      blas_handle_R, CUBLAS_OP_N, CUBLAS_OP_T,
      head_dim * SLSTM_NUM_GATES, head_dim, batch_size,
      &alpha,
      g_r, hidden_size * SLSTM_NUM_GATES, head_dim * SLSTM_NUM_GATES,
      s,   hidden_size,                head_dim,
      &beta_sum,
      dR,  head_dim * SLSTM_NUM_GATES, head_dim * head_dim * SLSTM_NUM_GATES,
      num_heads));

  cudaEventRecord(event_R, stream_R);
  cudaStreamWaitEvent(save_stream, event_R);

  // ============================================================
  // 4)  DISABLE bias aggregation kernel completely
  //    db stays ZERO (already memset).
  // ============================================================

  
  cudaError_t se = cudaStreamSynchronize(stream_b[0]);
  if (se != cudaSuccess) {
    printf("[DBG] stream_b[0] sync error: %s\n", cudaGetErrorString(se));
    res = 1;
  }

  // record event_b[0] anyway so downstream waits keep working
  cudaEventRecord(event_b[0], stream_b[0]);

  for (uint i = 0; i < _NUM_BLAS_STREAMS; i++) {
    cudaStreamWaitEvent(save_stream, event_b[i]);
  }
  cudaStreamWaitEvent(save_stream, event_R);

  cublasSetStream(blas_handle, save_stream);
  return res;
}

int BackwardPassCut::IterateInternal(const SLSTM_DTYPE_R *R_t, // [H*4,H]
                                     const SLSTM_DTYPE_B *b,
                                     const SLSTM_DTYPE_S *s, // [N,H]
                                     const uint s_stride,
                                     const SLSTM_DTYPE_S *s_new, // [N,H]
                                     const uint s_new_stride,
                                     const SLSTM_DTYPE_S *ds_new, // [N,H]
                                     const uint ds_new_stride,
                                     SLSTM_DTYPE_S *ds, // [N,H]
                                     const uint ds_stride, 
                                     const SLSTM_DTYPE_G *gate_cache_r,   
                                    const SLSTM_DTYPE_G *gate_cache_i,  
                                    SLSTM_DTYPE_G *g_r_out,             
                                    SLSTM_DTYPE_G *g_i_out,             
                                    SLSTM_DTYPE_G *g_b_out )
                                      { // [N,H*4]

  const SLSTM_DTYPE_R alpha = scalar_one<SLSTM_DTYPE_R>();
  const SLSTM_DTYPE_R beta_sum = scalar_one<SLSTM_DTYPE_R>(); // Accumulate into
                                                              // output matrix!

  const int batch_size = data_->batch_size;
  const int hidden_size = data_->hidden_size;
  const int num_heads = data_->num_heads;
  const int head_dim = hidden_size / num_heads;
  const cudaStream_t stream_R = data_->stream_R;
  const cudaEvent_t event_R = data_->event_R;

  int res = 0;

  // Compute launch configuration for pointwise operations kernel.
  uint gridDimHead =
      _min(_max(32, round_to_power2(head_dim)), MAX_THREADS_PER_BLOCK);
  uint gridDimBatch = _max(1, _min(MAX_THREADS_PER_BLOCK / gridDimHead,
                                   round_to_power2(batch_size)));

  const dim3 blockDim(gridDimHead, gridDimBatch, 1);

  const dim3 gridDim((head_dim + blockDim.x - 1) / blockDim.x,
                     (batch_size + blockDim.y - 1) / blockDim.y, num_heads);
  SLSTMPointwiseBackward<<<gridDim, blockDim, 0, stream_R>>>(
  batch_size, hidden_size, num_heads,
  s, s_stride,
  gate_cache_r, gate_cache_i,   
  b,
  s_new, s_new_stride,
  ds_new, ds_new_stride,
  ds, ds_stride,
  g_r_out, g_i_out, g_b_out     
);
  auto cuda_res = cudaPeekAtLastError();
  if (cuda_res != cudaSuccess) {
    res = 1;
  }

  cudaEventRecord(event_R, stream_R);

  return res;
}

int BackwardPassCut::Run(const int steps,
                         const SLSTM_DTYPE_R *R_t,
                         const SLSTM_DTYPE_B *b,
                         const SLSTM_DTYPE_S *s,
                         const SLSTM_DTYPE_S *ds_new,
                         const SLSTM_DTYPE_G *gate_cache_r,
                         const SLSTM_DTYPE_G *gate_cache_i,
                         SLSTM_DTYPE_R *dR,
                         SLSTM_DTYPE_B *db,
                         SLSTM_DTYPE_S *ds,
                         SLSTM_DTYPE_G *g_r,
                         SLSTM_DTYPE_G *g_i,
                         SLSTM_DTYPE_G *g_bias) {
  printf("[PATH] BackwardPassCut::Run steps=%d\n", steps);
  const SLSTM_DTYPE_R alpha = scalar_one<SLSTM_DTYPE_R>();
  const SLSTM_DTYPE_R beta_sum = scalar_one<SLSTM_DTYPE_R>();
  const blas<void>::set_pointer_mode scoped1(data_->main_blas_handle);
  printf("[DBG] ENTER BackwardPassCut::Run steps=%d\n", steps);
  const int batch_size = data_->batch_size;
  const int hidden_size = data_->hidden_size;
  const int num_heads = data_->num_heads;
  const int head_dim = hidden_size / num_heads;
  const int BH = batch_size * hidden_size;

  const cublasHandle_t blas_handle = data_->main_blas_handle;
  const cublasHandle_t blas_handle_R = data_->blas_handle_R;

  cudaStream_t save_stream;
  cudaStream_t *stream_b = data_->stream_b;
  cudaStream_t stream_R = data_->stream_R;

  bool use_input_stream = false;
  if (cublasGetStream(blas_handle, &save_stream) == CUBLAS_STATUS_SUCCESS) {
    use_input_stream = true;
  }

  // -----------------------
  // sizes
  // -----------------------
  const size_t dR_elems =
      (size_t)num_heads * (size_t)head_dim * (size_t)SLSTM_NUM_GATES * (size_t)head_dim; // heads * (4Hd) * Hd
  const size_t db_elems =
      (size_t)hidden_size * (size_t)SLSTM_NUM_GATES; // 4H

  const size_t gate_elems =
      (size_t)steps * (size_t)BH * (size_t)SLSTM_NUM_GATES; // steps * B*H * 4

  const size_t ds_elems =
      (size_t)BH; // 
  //  
  // const size_t ds_elems = (size_t)(steps + 1) * (size_t)BH;

  // -----------------------
  // 1) dR/db zero init
  // -----------------------
  cudaError_t e1 = cudaMemsetAsync(dR, 0, dR_elems * sizeof(SLSTM_DTYPE_R), stream_R);
  cudaError_t e2 = cudaMemsetAsync(db, 0, db_elems * sizeof(SLSTM_DTYPE_B), stream_b[0]);
  if (e1 != cudaSuccess || e2 != cudaSuccess) return 1;

  // -----------------------
  // DBG helper: finite check
  // -----------------------
  auto dbg_check_finite = [&](const char* tag,
                              const float* ptr, size_t elems,
                              cudaStream_t st) -> int {
    int *d_has_nan = nullptr;
    int h_has_nan = 0;

    cudaError_t ce = cudaMalloc((void**)&d_has_nan, sizeof(int));
    if (ce != cudaSuccess) {
      printf("[DBG] %s: cudaMalloc failed\n", tag);
      return 1;
    }

    cudaMemsetAsync(d_has_nan, 0, sizeof(int), st);
    int blocks = (int)((elems + 255) / 256);
    CheckFiniteKernel<<<blocks, 256, 0, st>>>(ptr, elems, d_has_nan);

    cudaMemcpyAsync(&h_has_nan, d_has_nan, sizeof(int),
                    cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    cudaFree(d_has_nan);

    printf("[DBG] %s has_nan=%d (elems=%zu)\n", tag, h_has_nan, elems);
    return h_has_nan;
  };

  // -----------------------
  // (optional) check after memset 
  // -----------------------
  dbg_check_finite("after memset: dR", (const float*)dR, dR_elems, stream_R);
  dbg_check_finite("after memset: db", (const float*)db, db_elems, stream_b[0]);

  // -----------------------
  // 3) Main loop (pointwise backward)
  // -----------------------
  const cudaEvent_t event_R = data_->event_R;
  const cudaEvent_t *event_b = data_->event_b;

  int res = 0;
  const uint state_stride = (uint)(steps + 1) * (uint)BH;

  cublasSetStream(blas_handle_R, stream_R);
  cublasPointerMode_t pm;

  cublasGetPointerMode(blas_handle_R, &pm);
  printf("[DBG] blas_handle_R pointer_mode=%s\n",
        (pm == CUBLAS_POINTER_MODE_HOST ? "HOST" : "DEVICE"));

  cublasSetPointerMode(blas_handle_R, CUBLAS_POINTER_MODE_HOST);

  for (int t = steps - 1; t >= 0; --t) {
    res |= IterateInternal(
    R_t, b,
    s + (size_t)t * (size_t)BH, state_stride,
    s + (size_t)(t + 1) * (size_t)BH, state_stride,
    ds_new + (size_t)(t + 1) * (size_t)BH, state_stride,
    ds, (uint)BH,
    /* gate_cache_r */ gate_cache_r + (size_t)t * (size_t)BH * (size_t)SLSTM_NUM_GATES,
    /* gate_cache_i */ gate_cache_i + (size_t)t * (size_t)BH * (size_t)SLSTM_NUM_GATES,
    g_r   + (size_t)t * (size_t)BH * (size_t)SLSTM_NUM_GATES,
    g_i   + (size_t)t * (size_t)BH * (size_t)SLSTM_NUM_GATES,
    g_bias+ (size_t)t * (size_t)BH * (size_t)SLSTM_NUM_GATES
);
    size_t gate_slice = (size_t)BH * (size_t)SLSTM_NUM_GATES;
    dbg_check_finite("t slice g_r", (const float*)(g_r + (size_t)t * gate_slice), gate_slice, stream_R);
    dbg_check_finite("t slice g_i", (const float*)(g_i + (size_t)t * gate_slice), gate_slice, stream_R);
    dbg_check_finite("t slice g_b", (const float*)(g_bias + (size_t)t * gate_slice), gate_slice, stream_R);

  }

  // ============================================================
  // (A) AFTER pointwise-backward loop: g_r / g_i / g_bias / ds 
  // ============================================================
  // g_r / g_i / g_bias device float
  dbg_check_finite("after pointwise: g_r",    (const float*)g_r,    gate_elems, stream_R);
  dbg_check_finite("after pointwise: g_i",    (const float*)g_i,    gate_elems, stream_R);
  dbg_check_finite("after pointwise: g_bias", (const float*)g_bias, gate_elems, stream_R);
  dbg_check_finite("after pointwise: ds",     (const float*)ds,     ds_elems,   stream_R);

  // -----------------------
  // 4) gemm for dR
  // -----------------------
  for (int t = 0; t < steps; ++t) {
    const float beta = (t == 0 ? 0.0f : 1.0f);  // 

    const float* g_r_t =
        (const float*)(g_r + (size_t)t * (size_t)BH * (size_t)SLSTM_NUM_GATES);
    const float* s_t =
        (const float*)(s   + (size_t)t * (size_t)BH);

    cublasStatus_t st = cublasSgemm(
        blas_handle_R,
        CUBLAS_OP_N, CUBLAS_OP_T,
        /* m */ hidden_size * SLSTM_NUM_GATES,  // 4H
        /* n */ hidden_size,                    // H
        /* k */ batch_size,                     // B
        &alpha,                                 //
        g_r_t, hidden_size * SLSTM_NUM_GATES,   // lda = 4H
        s_t,   hidden_size,                     // ldb = H
        &beta,                                  //
        (float*)dR, hidden_size * SLSTM_NUM_GATES // ldc = 4H
    );

    if (st != CUBLAS_STATUS_SUCCESS) {
      printf("[ERR] cublasSgemm failed at t=%d\n", t);
      res = 1;
      break;
  }
}

  // ============================================================
  // (B) AFTER gemmsb: dR 
  // ============================================================
  // dbg_check_finite("after gemmsb: dR", (const float*)dR, dR_elems, stream_R);

  // // -----------------------
  // // 5) bias grad kernel
  // // -----------------------
  cudaStreamWaitEvent(stream_b[0], event_R, 0);
  
  if (SLSTM_SIMPLE_AGG) {
    gradientBiasAggregationKernel<<<
        CEIL_DIV(SLSTM_NUM_GATES * hidden_size, 512), 512, 0, stream_b[0]>>>(
        hidden_size, batch_size, num_heads, steps,
        SLSTM_NUM_GATES, SLSTM_NUM_GATES,
        g_r, g_bias, db);
  } else {
    gradientBiasAggregationKernel<<<
        CEIL_DIV(SLSTM_NUM_GATES * hidden_size, 512), 512, 0, stream_b[0]>>>(
        hidden_size, batch_size, num_heads, steps,
        SLSTM_NUM_GATES, SLSTM_NUM_GATES,
        g_i, g_bias, db);
  }
  if (cudaPeekAtLastError() != cudaSuccess) res = 1;

  // ============================================================
  // (C) AFTER bias aggregation kernel: db 
  // ============================================================
  // dbg_check_finite("after bias kernel: db", (const float*)db, db_elems, stream_b[0]);

  // -----------------------
  // 6) sync events
  // -----------------------
  for (uint j = 0; j < _NUM_BLAS_STREAMS; j++) {
    cudaEventRecord(event_b[j], stream_b[j]);
    if (use_input_stream) cudaStreamWaitEvent(save_stream, event_b[j]);
    cudaStreamWaitEvent(data_->main_stream, event_b[j]);
  }
  if (use_input_stream) cublasSetStream(blas_handle, save_stream);

  return res;
}

}