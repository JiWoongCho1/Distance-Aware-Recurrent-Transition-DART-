from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd import Function

from .slstm_cuda import load_slstm_ext

# @dataclass
# class _OpCacheKey:
#     training: bool
#     batch_size: int
#     hidden_size: int
#     num_heads: int
#     device_index: int
#     dtype: torch.dtype

# class _SLSTMAutogradFn(Function):
#     @staticmethod
#     def forward(ctx, x: Tensor, s0: Tensor, R: Tensor, b: Tensor,
#                 training: bool, num_heads: int, use_cut_backward: bool = False):

#         assert x.is_cuda, "x must be CUDA tensor"
#         ext = load_slstm_ext(verbose=False)

#         T, B, H = x.shape
#         head_dim = R.size(1)
#         if H != head_dim * num_heads:
#             raise RuntimeError(f"Hidden mismatch: x.H={H} but R implies {head_dim*num_heads}")

#         op = ext.sLSTMFunc(bool(training), int(B), int(H), int(num_heads))

#         states, gate_cache_r, gate_cache_i = op.forward(bool(training), x, s0, R, b)
#         ctx.B = int(B)
#         ctx.H = int(H)
#         ctx.T = int(T)              # (선택) 나중에 shape 체크할 때 유용

#         print("[DBG/FWD] states shape:", tuple(states.shape), "dtype:", states.dtype, "contig:", states.is_contiguous())
#         print("[DBG/FWD] gate_cache_r:", tuple(gate_cache_r.shape), gate_cache_r.dtype, gate_cache_r.is_contiguous())
#         print("[DBG/FWD] gate_cache_i:", tuple(gate_cache_i.shape), gate_cache_i.dtype, gate_cache_i.is_contiguous())
#         print("[DBG/FWD] R:", tuple(R.shape), R.dtype, R.is_contiguous())
#         print("[DBG/FWD] b:", tuple(b.shape), b.dtype, b.is_contiguous())

#         ctx.save_for_backward(R, b, states, gate_cache_r, gate_cache_i)
#         ctx.training = bool(training)
#         ctx.num_heads = int(num_heads)
#         ctx.use_cut_backward = bool(use_cut_backward)

#         return states 

#     @staticmethod
#     def backward(ctx, d_states: Tensor):
#         R, b, states, gate_cache_r, gate_cache_i = ctx.saved_tensors

#         ext = load_slstm_ext(verbose=False)

#         if d_states is None:
#             return (None,)*7
#         B = ctx.B
#         H = ctx.H
#         num_heads = ctx.num_heads

#         assert d_states.shape == states.shape
#         # ds_new = d_states[-1].contiguous()
#         ds_new = d_states[-1].contiguous()
#         op = ext.sLSTMFunc(bool(ctx.training), int(B), int(H), int(num_heads))
#         # ds_new = d_states[:, -1].contiguous()

#         R_t = R

#         # # op 인스턴스
#         # B = gate_cache_r.size(1)
#         # H = gate_cache_r.size(2) // 4 
#         # op = ext.sLSTMFunc(bool(ctx.training), int(B), int(H), int(ctx.num_heads))

#         if ctx.use_cut_backward:
#             out = op.backward_cut(R_t, b, states, gate_cache_r, gate_cache_i, ds_new)
#         else:
#             out = op.backward(R_t, b, states, gate_cache_r, gate_cache_i, ds_new)

#         dx, ds, dR, db = out
#         dx_out = dx
#         ds0_out = None
#         ds0 = ds[0].contiguous() 
#         # dx = None
#         # ds0 = None

#         return dx, ds0_out, dR, db, None, None, None


# def slstm_forward_states(x: Tensor, s0: Tensor, R: Tensor, b: Tensor,
#                          training: bool, num_heads: int,
#                          use_cut_backward: bool = False) -> Tensor:
#     return _SLSTMAutogradFn.apply(x, s0, R, b, training, num_heads, use_cut_backward)

class _SLSTM2InputAutogradFn(Function):
    @staticmethod
    def forward(ctx, x_gates, x_mxx, s0, R, b,
                training: bool, num_heads: int, hist_len: int, decay_tau: float,
                use_cut_backward: bool = False):

        ext = load_slstm_ext(verbose=False)
        T, B, _ = x_gates.shape
        H = x_mxx.shape[2]

        op = ext.sLSTMFunc(bool(training), int(B), int(H), int(num_heads))
        states, gate_cache_r, gate_cache_i = op.forward(
            bool(training), x_gates, x_mxx, s0, R, b, int(hist_len), float(decay_tau)
        )
        ctx.save_for_backward(x_gates, x_mxx, s0, R, b, states, gate_cache_r, gate_cache_i)
        ctx.training = bool(training)
        ctx.num_heads = int(num_heads)
        ctx.hist_len = int(hist_len)
        ctx.decay_tau = float(decay_tau)
        ctx.use_cut_backward = bool(use_cut_backward)

        return states, gate_cache_r, gate_cache_i

    @staticmethod
    def backward(ctx, d_states, d_gate_r, d_gate_i):
        x_gates, x_mxx, s0, R, b, states, gate_cache_r, gate_cache_i = ctx.saved_tensors
        ext = load_slstm_ext(verbose=False)

        if d_states is None:
            return (None,) * 10

        ds_new = d_states.select(0, 0).contiguous()   # (T+1,B,H)


        T = x_gates.size(0)
        B = x_gates.size(1)
        H = x_mxx.size(2)

        op = ext.sLSTMFunc(bool(ctx.training), int(B), int(H), int(ctx.num_heads))


        if ctx.use_cut_backward:
            out = op.backward_cut(R, b, states, gate_cache_r, gate_cache_i, ds_new, x_mxx)
        else:
            out = op.backward(R, b, states, gate_cache_r, gate_cache_i, ds_new, x_mxx)

        dx_gates, dx_mxx, ds, dR, db = out

        # shape 정리
        dx_gates = dx_gates.contiguous() if dx_gates is not None else None
        dx_mxx   = dx_mxx.contiguous()   if dx_mxx is not None else None
        ds0      = ds.contiguous()       if ds is not None else None

        if dR is not None and dR.shape != R.shape:
            dR = dR.view_as(R).contiguous()
        if db is not None and db.shape != b.shape:
            db = db.view_as(b).contiguous()

        return (dx_gates, dx_mxx, ds0, dR, db,
                None, None, None, None, None)
def slstm_forward_ext(x_gates, x_mxx, s0, R, b, training, num_heads, hist_len, decay_tau, use_cut_backward=False):
    return _SLSTM2InputAutogradFn.apply(
        x_gates, x_mxx, s0, R, b,
        training, num_heads, hist_len, decay_tau, use_cut_backward
    )