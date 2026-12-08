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

namespace {
uint round_to_power2(uint x) {
  uint pow2 = 1;
  while (x > 1) {
    x >>= 1;
    pow2 <<= 1;
  }
  return pow2;
}
__device__ inline int float_as_int(float x) { return __float_as_int(x); }
__device__ inline float int_as_float(int x) { return __int_as_float(x); }

__device__ inline void atomicMaxFloat(float* addr, float val) {
  int* addr_as_i = (int*)addr;
  int old = *addr_as_i, assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_as_i, assumed,
                    float_as_int(fmaxf(val, int_as_float(assumed))));
  } while (assumed != old);
}

__device__ inline void atomicMinFloat(float* addr, float val) {
  int* addr_as_i = (int*)addr;
  int old = *addr_as_i, assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_as_i, assumed,
                    float_as_int(fminf(val, int_as_float(assumed))));
  } while (assumed != old);
}
__global__ void DebugDRMaxAbs_t0(
    const float* y_prev,      // [B,H]  (y at time t)
    const float* g_bias_t0,    // [B,4H] (gate grad at time t)
    int B, int H,
    float* out_maxabs)        // single float on device
{
  // one thread does a small sample to keep it cheap
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    float m = 0.0f;
    // sample a few indices only (fast)
    int gi_list[4] = {0, H, 2*H, 3*H};   
    int hj_list[4] = {0, H/3, (2*H)/3, H-1};

    for (int b = 0; b < B; ++b) {
      for (int a = 0; a < 4; ++a) {
        float gb = g_bias_t0[b*(4*H) + gi_list[a]];
        for (int k = 0; k < 4; ++k) {
          float yp = y_prev[b*H + hj_list[k]];
          float v = fabsf(gb * yp);
          if (v > m) m = v;
        }
      }
    }
    *out_maxabs = m;
  }
}
struct StatsOut {
  float n_min, n_max;
  float y_maxabs;
  float dy_maxabs;
  float og_maxabs;
  int   n_le_eps;   
  int   total;
};

__global__ void DebugNStatsKernel(
    int B, int H, int num_heads,
    const SLSTM_DTYPE_S* s_new, uint s_new_stride,
    const SLSTM_DTYPE_S* ds_new, uint ds_new_stride,
    const SLSTM_DTYPE_G* gate_cache_r, 
    const SLSTM_DTYPE_B* b,
    float eps,
    StatsOut* out)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int BH = B * H;
  if (idx >= BH) return;

  // idx -> (col, hid)
  int col = idx / H;
  int hid = idx % H;

  // head split
  int head_dim = H / num_heads;
  int head = hid / head_dim;
  int row  = hid % head_dim;
  int head_idx = head * head_dim;

  int base_idx = col * H + (row + head_idx);

  float n_new = (float)type2float(s_new[base_idx + 2 * s_new_stride]);  // n_new_loc
  float y_new = (float)type2float(s_new[base_idx + 0 * s_new_stride]);  // y_new_loc
  float dy_t  = (float)type2float(ds_new[base_idx + 0 * ds_new_stride]); // ds_new y-part

  int stride4_base = col * (H * SLSTM_NUM_GATES) + row + SLSTM_NUM_GATES * head_idx;
  int o_idx = stride4_base + 3 * head_dim;

  float og = (float)type2float(gate_cache_r[o_idx]); 


  // atomic update
  atomicMinFloat(&out->n_min, n_new);
  atomicMaxFloat(&out->n_max, n_new);
  atomicMaxFloat(&out->y_maxabs, fabsf(y_new));
  atomicMaxFloat(&out->dy_maxabs, fabsf(dy_t));
  atomicMaxFloat(&out->og_maxabs, fabsf(og));

  if (n_new <= eps) atomicAdd(&out->n_le_eps, 1);
  atomicAdd(&out->total, 1);
}



__global__ void MaxAbsKernel(const float* x, size_t n, float* out_maxabs) {
  // block-wise reduction into shared memory
  extern __shared__ float sdata[];
  unsigned int tid = threadIdx.x;
  size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;

  float v = 0.0f;
  if (i < n) v = fabsf(x[i]);
  sdata[tid] = v;
  __syncthreads();

  // reduction
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      float a = sdata[tid];
      float b = sdata[tid + s];
      sdata[tid] = (a > b ? a : b);
    }
    __syncthreads();
  }

  // write block max
  if (tid == 0) out_maxabs[blockIdx.x] = sdata[0];
}

static float dbg_maxabs_device_float(const float* d_ptr, size_t elems, cudaStream_t st) {
  if (!d_ptr || elems == 0) return 0.0f;

  const int threads = 256;
  int blocks = (int)((elems + (size_t)threads - 1) / (size_t)threads);
  if (blocks < 1) blocks = 1;
  // cap blocks so we don't allocate insane temp for huge tensors
  if (blocks > 4096) blocks = 4096;

  float* d_block_max = nullptr;
  cudaMalloc((void**)&d_block_max, (size_t)blocks * sizeof(float));

  size_t shmem = (size_t)threads * sizeof(float);
  MaxAbsKernel<<<blocks, threads, shmem, st>>>(d_ptr, elems, d_block_max);

  // second pass on CPU (blocks <= 4096 so OK)
  std::vector<float> h(blocks);
  cudaMemcpyAsync(h.data(), d_block_max, (size_t)blocks * sizeof(float), cudaMemcpyDeviceToHost, st);
  cudaStreamSynchronize(st);

  cudaFree(d_block_max);

  float m = 0.0f;
  for (int i = 0; i < blocks; ++i) if (h[i] > m) m = h[i];
  return m;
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

  if (idx == 0 || idx == 32 || idx == 64 || idx == 96) {
    float res_dbg = 0.f;
    float maxabs = 0.f;
    for (uint t = 0; t < steps; t++) {
      for (uint b2 = 0; b2 < batch_size; b2++) {
        float v = type2float<SLSTM_DTYPE_G>(
          gate_gradients_i[(t * batch_size + b2) * hidden_size * SLSTM_NUM_GATES +
                           SLSTM_NUM_GATES * head_dim * head_idx +
                           gate_idx * head_dim + headint_idx]
        );
        res_dbg += v;
        float av = fabsf(v);
        if (av > maxabs) maxabs = av;
      }
    }
    printf("[DBG bias] idx=%u gate=%u headint=%u res=%f maxabs=%f\n",
           idx, gate_idx, headint_idx, res_dbg, maxabs);

    printf("[DBG kernel] steps=%u batch=%u hidden=%u num_heads=%u head_dim=%u\n",
           steps, batch_size, hidden_size, num_heads, head_dim);
    printf("[DBG kernel] gate_gradients_i[0]=%f\n",
           (float)type2float<SLSTM_DTYPE_G>(gate_gradients_i[0]));

    printf("[DBG kernel] gate_gradients_i[first]=%f\n",
           (float)type2float<SLSTM_DTYPE_G>(
             gate_gradients_i[0 * (batch_size*hidden_size*SLSTM_NUM_GATES) + 0]));
  }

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

namespace slstm {

struct BackwardPass::private_data {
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

BackwardPass::BackwardPass(const int batch_size, const int hidden_size,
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

BackwardPass::~BackwardPass() {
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

void BackwardPass::Set(const int batch_size, const int hidden_size,
                       const int num_heads, const cublasHandle_t &blas_handle,
                       const cudaStream_t &stream) {
  data_->batch_size = batch_size;
  data_->hidden_size = hidden_size;
  data_->main_blas_handle = blas_handle;
  data_->main_stream = stream;
  data_->num_heads = num_heads;
}

int BackwardPass::Iterate(const cudaStream_t &stream,
                          const SLSTM_DTYPE_R *R_t,    // [H*4,H]
                          const SLSTM_DTYPE_B *b,      // [H*4]
                          const SLSTM_DTYPE_S *s,      // [N,H]
                          const SLSTM_DTYPE_S *s_new,  // [N,H]
                          const SLSTM_DTYPE_S *ds_new, // [N,H]
                          const SLSTM_DTYPE_G *gate_cache_r,   
                          const SLSTM_DTYPE_G *gate_cache_i,
                          const SLSTM_DTYPE_W *x_mxx_t_ptr,
                          SLSTM_DTYPE_W *dx_mxx_t_ptr,
                          SLSTM_DTYPE_R *dR,           // [H,H*4]
                          SLSTM_DTYPE_B *db,           // [H*4]
                          SLSTM_DTYPE_S *ds,           // [N,H]
                          SLSTM_DTYPE_G *g_r,          // [N,H*4]
                          SLSTM_DTYPE_G *g_i,
                          SLSTM_DTYPE_G *g_b) { // [N]

  printf("[PATH] BackwardPass::Iterate\n");
  const SLSTM_DTYPE_R alpha = scalar_one<SLSTM_DTYPE_R>();
  const SLSTM_DTYPE_R beta_sum = scalar_one<SLSTM_DTYPE_R>(); // Accumulate into
                                                              // output matrix!
  const SLSTM_DTYPE_R beta_assign = scalar_zero<SLSTM_DTYPE_R>();

  const blas<void>::set_pointer_mode scoped1(data_->main_blas_handle);
  int res = 0;
  const int batch_size = data_->batch_size;
  const int hidden_size = data_->hidden_size;
  const int num_heads = data_->num_heads;
  const uint head_dim = hidden_size / num_heads;
  const cublasHandle_t blas_handle = data_->main_blas_handle;

  cudaStream_t *stream_b = data_->stream_b;
  cudaStream_t stream_R = data_->stream_R;
  const cublasHandle_t blas_handle_R = data_->blas_handle_R;

  cudaEvent_t event_R = data_->event_R;
  cudaEvent_t *event_b = data_->event_b;
  // cudaEvent_t event5 = data_->event[_NUM_BLAS_STREAMS];

  const cudaEvent_t event = data_->event_b[0];

  cudaStream_t save_stream;
  cublasGetStream(blas_handle, &save_stream);

  // Make sure inputs are ready before using them.
  if (stream) {
    cudaEventRecord(event, stream);
    cudaStreamWaitEvent(stream_R, event, 0);
  }
  const uint BH = batch_size * hidden_size;
  IterateInternal(
  R_t, b,
  s, BH,
  s_new, BH,
  ds_new, BH,
  ds, BH,
  gate_cache_r, gate_cache_i,
  g_r, g_i, g_b,
  x_mxx_t_ptr, dx_mxx_t_ptr
);

  // Wait for pointwise operations to complete since there's a
  // data dependency between its output (`v`) and the following matmuls.
  for (uint i = 0; i < _NUM_BLAS_STREAMS; i++) {
    cudaStreamWaitEvent(stream_b[i], event_R, 0);
  }

  cublasSetStream(blas_handle_R, stream_R);
  blas<SLSTM_DTYPE_R>::gemmsb(
      blas_handle_R, CUBLAS_OP_N, CUBLAS_OP_T, head_dim * SLSTM_NUM_GATES,
      head_dim, batch_size, &alpha, g_r, hidden_size * SLSTM_NUM_GATES,
      head_dim * SLSTM_NUM_GATES, s, hidden_size, head_dim, &beta_sum, dR,
      head_dim * SLSTM_NUM_GATES, head_dim * head_dim * SLSTM_NUM_GATES,
      num_heads);
  cudaEventRecord(event_R, stream_R);
  cudaStreamWaitEvent(save_stream, event_R);

  cudaStreamWaitEvent(stream_b[0], event, 0);
  if (SLSTM_SIMPLE_AGG) {
    gradientBiasAggregationKernel<<<
        CEIL_DIV(SLSTM_NUM_GATES * hidden_size, 512), 512, 0, stream_b[0]>>>(
        hidden_size, batch_size, num_heads, 1, SLSTM_NUM_GATES, SLSTM_NUM_GATES,
        g_r, g_b, db);
  } else {
    gradientBiasAggregationKernel<<<
        CEIL_DIV(SLSTM_NUM_GATES * hidden_size, 512), 512, 0, stream_b[0]>>>(
        hidden_size, batch_size, num_heads, 1, SLSTM_NUM_GATES, SLSTM_NUM_GATES,
        g_i, g_b, db);
  }
  auto cuda_res = cudaPeekAtLastError();
  if (cuda_res != cudaSuccess) {
    res = 1;
  }
  cudaEventRecord(event_b[0], stream_b[0]);

  for (uint i = 0; i < _NUM_BLAS_STREAMS; i++) {
    cudaStreamWaitEvent(save_stream, event_b[i]);
  }
  cudaStreamWaitEvent(save_stream, event_R);
  cublasSetStream(blas_handle, save_stream);
  return res;
}

int BackwardPass::IterateInternal(const SLSTM_DTYPE_R *R_t,
                                  const SLSTM_DTYPE_B *b,
                                  const SLSTM_DTYPE_S *s, const uint s_stride,
                                  const SLSTM_DTYPE_S *s_new, const uint s_new_stride,
                                  const SLSTM_DTYPE_S *ds_new, const uint ds_new_stride,
                                  SLSTM_DTYPE_S *ds, const uint ds_stride,
                                  const SLSTM_DTYPE_G *gate_cache_r,
                                  const SLSTM_DTYPE_G *gate_cache_i,
                                  SLSTM_DTYPE_G *g_r,
                                  SLSTM_DTYPE_G *g_i,
                                  SLSTM_DTYPE_G *g_b,
                                  const SLSTM_DTYPE_W *x_mxx_t_ptr,
                                  SLSTM_DTYPE_W *dx_mxx_t_ptr) { // [N,H*4]

  const SLSTM_DTYPE_R alpha = scalar_one<SLSTM_DTYPE_R>();
  const SLSTM_DTYPE_R beta_sum = scalar_one<SLSTM_DTYPE_R>(); // Accumulate into
                                                              // output matrix!

  const int batch_size = data_->batch_size;
  const int hidden_size = data_->hidden_size;
  const int num_heads = data_->num_heads;
  const int head_dim = hidden_size / num_heads;
  const cublasHandle_t blas_handle_R = data_->blas_handle_R;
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

  size_t gate_bytes =
    (size_t)batch_size *
    (size_t)hidden_size *
    (size_t)SLSTM_NUM_GATES *
    sizeof(SLSTM_DTYPE_G);

  size_t bias_bytes =
    (size_t)hidden_size *
    (size_t)SLSTM_NUM_GATES *
    sizeof(SLSTM_DTYPE_G);
  

  SLSTMPointwiseBackward<<<gridDim, blockDim, 0, stream_R>>>(
    batch_size, hidden_size, num_heads,
    s, s_stride,
    gate_cache_r, gate_cache_i,
    b,
    s_new, s_new_stride,
    ds_new, ds_new_stride,
    ds, ds_stride,
    g_r, g_i, g_b,
    x_mxx_t_ptr,
    dx_mxx_t_ptr
  );

  auto cuda_res = cudaPeekAtLastError();
  if (cuda_res != cudaSuccess) {
    fprintf(stderr, "CUDA kernel error: %s\n",
            cudaGetErrorString(cuda_res));
    res = 1;
  }

  if (res != 0) {
    fprintf(stderr, "Error during pointwise kernels.\n");
  }
  // Signal completion of pointwise operations for data_-dependent streams.
  // cudaEventRecord(event_R[i], stream_R[i]);

  // auto blas_res = blas<SLSTM_DTYPE_R>::gemmsb(
  //     blas_handle_R, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, batch_size,
  //     head_dim * SLSTM_NUM_GATES, &alpha, R_t, head_dim,
  //     SLSTM_NUM_GATES * head_dim * head_dim, g_r, hidden_size * SLSTM_NUM_GATES,
  //     head_dim * SLSTM_NUM_GATES, &beta_sum, ds, hidden_size, head_dim,
  //     num_heads);

  cudaEventRecord(event_R, stream_R);

  // if (blas_res != CUBLAS_STATUS_SUCCESS) {
  //   res = 1;
  // }
  if (res != 0) {
    fprintf(stderr, "Error during alternating matmul.\n");
  }
  return res;
}


int BackwardPass::Run(const int steps,
                      const SLSTM_DTYPE_R *R_t,
                      const SLSTM_DTYPE_B *b,
                      const SLSTM_DTYPE_S *s,
                      const SLSTM_DTYPE_G *gate_cache_r,  
                      const SLSTM_DTYPE_G *gate_cache_i,
                      const SLSTM_DTYPE_S *ds_new,
                      const SLSTM_DTYPE_W *x_mxx,   
                      SLSTM_DTYPE_W *dx_mxx, 
                      SLSTM_DTYPE_R *dR,
                      SLSTM_DTYPE_B *db,
                      SLSTM_DTYPE_S *ds,
                      SLSTM_DTYPE_G *g_r,
                      SLSTM_DTYPE_G *g_i,
                      SLSTM_DTYPE_G *g_bias
                    ) {
  printf("[PATH] BackwardPass::Run steps=%d\n", steps);
  const SLSTM_DTYPE_R alpha = scalar_one<SLSTM_DTYPE_R>();
  const SLSTM_DTYPE_R beta_sum = scalar_one<SLSTM_DTYPE_R>(); // Accumulate into
                                                              // output matrix!
  const SLSTM_DTYPE_R beta_assign = scalar_zero<SLSTM_DTYPE_R>();
  const blas<void>::set_pointer_mode scoped1(data_->main_blas_handle);

  const int batch_size = data_->batch_size;
  const int hidden_size = data_->hidden_size;
  const int num_heads = data_->num_heads;
  const int head_dim = hidden_size / num_heads;

  const cublasHandle_t blas_handle = data_->main_blas_handle;
  const cudaEvent_t event_R = data_->event_R;
  const cudaEvent_t *event_b = data_->event_b;

  const int BH = batch_size * hidden_size;
  cudaStream_t save_stream;
  cudaStream_t *stream_b = data_->stream_b;
  cudaStream_t stream_R = data_->stream_R;
  const cublasHandle_t blas_handle_R = data_->blas_handle_R;
  bool use_input_stream = false;
  int res = 0;

  if (cublasGetStream(blas_handle, &save_stream) == CUBLAS_STATUS_SUCCESS) {
    use_input_stream = true;
  } else {
    use_input_stream = false;
  }
  // const uint state_stride = (steps + 1) * BH;
  const uint state_stride = (steps + 1) * BH;
  cublasSetStream(blas_handle_R, stream_R);

  const size_t db_elems   = (size_t)hidden_size * (size_t)SLSTM_NUM_GATES;            // 4H
  const size_t gate_elems = (size_t)steps * (size_t)BH * (size_t)SLSTM_NUM_GATES;     // steps*B*H*4
  const size_t dR_elems   = (size_t)num_heads * (size_t)head_dim * (size_t)SLSTM_NUM_GATES * (size_t)head_dim;

  cudaMemsetAsync(g_r,    0, gate_elems * sizeof(SLSTM_DTYPE_G), stream_R);
  cudaMemsetAsync(g_i,    0, gate_elems * sizeof(SLSTM_DTYPE_G), stream_R);
  cudaMemsetAsync(g_bias, 0, gate_elems * sizeof(SLSTM_DTYPE_G), stream_R);

  cudaMemsetAsync(ds, 0, (size_t)batch_size * (size_t)hidden_size * sizeof(SLSTM_DTYPE_S), stream_R);
  cudaMemsetAsync(db,     0, db_elems   * sizeof(SLSTM_DTYPE_B), stream_b[0]);
  cudaMemsetAsync(dR,     0, dR_elems   * sizeof(SLSTM_DTYPE_R), stream_R);

  cudaMemsetAsync(ds, 0, (size_t)SLSTM_NUM_STATES * (size_t)BH * sizeof(SLSTM_DTYPE_S), stream_R);

  const size_t gate_slice_elems = (size_t)BH * (size_t)SLSTM_NUM_GATES;
  printf("[PTR] g_r=%p g_i=%p g_bias=%p gate_cache_r=%p gate_cache_i=%p\n",
       (void*)g_r, (void*)g_i, (void*)g_bias,
       (void*)gate_cache_r, (void*)gate_cache_i);

  // rough overlap check (bytes)
  size_t gate_total_elems = (size_t)steps * (size_t)BH * (size_t)SLSTM_NUM_GATES;
  size_t gate_total_bytes = gate_total_elems * sizeof(SLSTM_DTYPE_G);
  const SLSTM_DTYPE_W* x_mxx_t_ptr  = x_mxx  + (size_t)t * (size_t)BH;   // [B,H]
  SLSTM_DTYPE_W*       dx_mxx_t_ptr = dx_mxx + (size_t)t * (size_t)BH;   // [B,H]

  uintptr_t gr0 = (uintptr_t)g_r, gr1 = gr0 + gate_total_bytes;
  uintptr_t gb0 = (uintptr_t)g_bias, gb1 = gb0 + gate_total_bytes;

  int overlap = !(gr1 <= gb0 || gb1 <= gr0);
  printf("[PTR] g_r <-> g_bias overlap? %d (gate_total_bytes=%zu)\n", overlap, gate_total_bytes);

  for (int t = steps - 1; t >= 0; --t) {
    
    res |= IterateInternal(
      R_t, b,
      s + (size_t)t * (size_t)BH,                 state_stride,
      s + (size_t)(t + 1) * (size_t)BH,           state_stride,
      ds_new + (size_t)(t + 1) * (size_t)BH,      state_stride,
      ds,          (uint)BH,
      gate_cache_r + (size_t)t * (size_t)BH * SLSTM_NUM_GATES,
      gate_cache_i + (size_t)t * (size_t)BH * SLSTM_NUM_GATES,
      g_r + (size_t)t * (size_t)BH * SLSTM_NUM_GATES,
      g_i + (size_t)t * (size_t)BH * SLSTM_NUM_GATES,
      g_bias + (size_t)t * (size_t)BH * SLSTM_NUM_GATES,
      x_mxx_t_ptr,
      dx_mxx_t_ptr
    );

    size_t BH_elems = (size_t)BH;
    size_t gate_slice_elems = (size_t)BH * (size_t)SLSTM_NUM_GATES;

  }

  if (res != 0) {
    fprintf(stderr, "Error during alternating kernels.\n");
  }

  // for (uint i = 0; i < _NUM_BLAS_STREAMS; i++) {
  //   cudaStreamWaitEvent(stream_b[i], event_R, 0);
  // }

  auto blas_err = blas<SLSTM_DTYPE_R>::gemmsb(
      blas_handle_R, CUBLAS_OP_N, CUBLAS_OP_T, head_dim * SLSTM_NUM_GATES,
      head_dim, batch_size * steps, &alpha, g_r, hidden_size * SLSTM_NUM_GATES,
      head_dim * SLSTM_NUM_GATES, s, hidden_size, head_dim, &beta_sum, dR,
      head_dim * SLSTM_NUM_GATES, head_dim * head_dim * SLSTM_NUM_GATES,
      num_heads);
  printf("[DBG] gemmsb status=%d\n", (int)blas_err);
  res |= (blas_err == CUBLAS_STATUS_SUCCESS) ? 0 : 1;
  if (res != 0) {
    fprintf(stderr, "Error during dR matmul.\n");
  }
  cudaStreamWaitEvent(stream_b[0], event_R, 0);
  cudaEventSynchronize(event_R);
  if (SLSTM_SIMPLE_AGG) {
    gradientBiasAggregationKernel<<<
        CEIL_DIV(SLSTM_NUM_GATES * hidden_size, 512), 512, 0, stream_b[0]>>>(
        hidden_size, batch_size, num_heads, steps, SLSTM_NUM_GATES,
        SLSTM_NUM_GATES, g_r, g_bias, db);
  } else {
    gradientBiasAggregationKernel<<<
        CEIL_DIV(SLSTM_NUM_GATES * hidden_size, 512), 512, 0, stream_b[0]>>>(
        hidden_size, batch_size, num_heads, steps, SLSTM_NUM_GATES,
        SLSTM_NUM_GATES, g_i, g_bias, db);
  }
  auto cuda_res = cudaPeekAtLastError();
  if (cuda_res != cudaSuccess) {
    res = 1;
  }

  for (uint j = 0; j < _NUM_BLAS_STREAMS; j++) {
    cudaEventRecord(event_b[j], stream_b[j]);
    if (use_input_stream) {
      cudaStreamWaitEvent(save_stream, event_b[j]);
    }
    cudaStreamWaitEvent(data_->main_stream, event_b[j]);
  }
  if (use_input_stream) {
    cublasSetStream(blas_handle, save_stream);
  }
  return res;
}

} // namespace slstm