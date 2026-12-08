import torch
import torch.nn as nn
from torch.autograd import Function
import torch.nn.functional as F
import math
from torch.cuda.amp import autocast
from collections import deque

class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GRL(nn.Module):
    def __init__(self, lambda_=1.0):
        super(GRL, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversal.apply(x, self.lambda_)
    

class SurpriseScalarGateLSTMCellCore(nn.Module):
    """지수 게이팅 + 정규화(n_t) + 안정화(m_t)를 적용한 sLSTM 셀 코어."""
    def __init__(self, input_size, hidden_size,
                 gamma=1.0, use_alpha=False, d_max=0.3, hist_len = 6, dist_alpha = 1, decay_tau = 1,
                 f_keep_floor=0.05, io_gain_floor=0.1, eps=1e-6, mode: str = "simlstm", maha_eps: float = 1e-3, gain_output = False, num_heads = 1):
        super().__init__()
        H, D = hidden_size, input_size
        self.H, self.D = H, D
        self.gamma = float(gamma)
        self.use_alpha = bool(use_alpha)
        self.d_max = float(d_max)
        self.f_keep_floor = float(f_keep_floor)
        self.io_gain_floor = float(io_gain_floor)
        self.eps = float(eps)
        self.mode = mode
        self.b_hh = nn.Parameter(torch.zeros(4*H))
        ## 거리기반 유사도
        self.hist_len = int(hist_len)
        self.dist_alpha = float(dist_alpha)
        self.decay_tau = float(decay_tau)
        self.w_mh_sim = nn.Linear(H, H, bias=False)
        self.maha_eps = float(maha_eps) 
        self.A_full = nn.Parameter(torch.eye(H))  # 아이덴티티로 시작 (안정)
        self.num_heads = int(num_heads)
        assert H % num_heads == 0
        self.Hd = H // num_heads
        self.W_q = nn.Linear(H, num_heads * self.Hd, bias=False)   # mxx_t → query
        self.W_k = nn.Linear(H, num_heads * self.Hd , bias=False)  # h_hist → key
        self.A_head = nn.Parameter(torch.stack([torch.eye(self.Hd) for _ in range(self.num_heads)], dim=0))
        self.gain_output = gain_output ## output gate gain 할 건지
        
        self.gain_mlp = nn.Sequential(
            nn.Linear(1, 16, bias=True),
            nn.Tanh(),              # 비선형
            nn.Linear(16, 1, bias=True),
            nn.Tanh()             # 
        )
        nn.init.constant_(self.gain_mlp[2].weight, 0.0)
        nn.init.constant_(self.gain_mlp[2].bias,   0.0)
        
        # ---- x-경로: 시간축 전체에서 한 번에 계산할 것 ----
        self.W_x  = nn.Linear(D, 4*H, bias=True)   # 게이트용
        self.W_mx = nn.Linear(D, H,   bias=False)  # 유사도용
        self.x_proj_for_sim = nn.Linear(D, H, bias=False)  # (옵션) alpha용

        # ---- h-경로: 4H(게이트) + H(sim용) = 5H 를 한 방에 뽑는다 ----
        self.W_hm = nn.Linear(H, 5*H, bias=False)  # 앞 4H는 W_h, 뒤 H는 W_mh 역할
        self.gain_output = gain_output

        # forget bias +1 안정화(장기기억 유지)
        with torch.no_grad():
            b = self.W_x.bias.view(4, H)
            b[1].add_(1.0)  # f 섹션

    def _get_ltri(self):
        A = self.A_head  # [nH, Hd, Hd]
        Ltri = torch.tril(A)
        diag = torch.diagonal(Ltri, 0, dim1=-2, dim2=-1)
        diag_pos = F.softplus(diag) + self.maha_eps
        return Ltri - torch.diag_embed(diag) + torch.diag_embed(diag_pos)
    
    def _maha_distance_multihead(self, q, k):
        """
        q: [B,nH,Hd]
        k: [B,nH,L,Hd]
        return d: [B,nH,L]
        """
        B, nH, L, Hd = k.shape
        delta = k - q.unsqueeze(2)   # [B,nH,L,Hd]

        A = self.A_head              # [nH,Hd,Hd]
        Ltri = torch.tril(A)         # [nH,Hd,Hd]
        diag = torch.diagonal(Ltri, 0, dim1=-2, dim2=-1)              # [nH,Hd]
        diag_pos = F.softplus(diag) + self.maha_eps                   # [nH,Hd]
        Ltri = Ltri - torch.diag_embed(diag) + torch.diag_embed(diag_pos)

        # y = delta @ Ltri(head별)  -> einsum이 가장 깔끔
        # y = torch.einsum("bnhl d, nhd e -> bnhl e", delta, Ltri)  # [B,nH,L,Hd]
        # y = torch.einsum("bnhld,nhde->bnhle", delta, Ltri)  # [B,nH,L,Hd]
        y = torch.einsum("bnld,nde->bnle", delta, Ltri)   # [B,nH,L,Hd]
        d2 = (y * y).sum(dim=-1)   # [B,nH,L]
        d  = torch.sqrt(d2 + 1e-12)
        return d
    def _cos_distance_multihead(self, q, k):
        """
        q: [B,nH,Hd]
        k: [B,nH,L,Hd]  (이미 normalize되어 있으면 cos = dot)
        return d: [B,nH,L]  (distance-like)
        """
        # cos ∈ [-1, 1]
        cos = (q.unsqueeze(2) * k).sum(dim=-1)   # [B,nH,L]

        # (선택 A) [0,1]로 스케일 후 distance-like:
        # s = (cos+1)/2 ∈ [0,1], d = 1 - s ∈ [0,1]
        s = ((cos + 1.0) * 0.5).clamp(1e-5, 1 - 1e-5)
        d = 1.0 - s

        # (선택 B) 더 직관적으로: d = 1 - cos  (범위 [0,2])
        # d = (1.0 - cos).clamp_min(0.0)

        return d

    def _maha_distance(self, u: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
            """
            u: [B,H], V: [B,L,H]  (정규화된 벡터 권장)
            반환: d in [B,L]
            """
            B, L, H = V.shape
            delta = V - u.unsqueeze(1)                 # [B,L,H]

            # 하삼각 L 구성: diag는 softplus로 양수 보장
            A = self.A_full
            Ltri = torch.tril(A)
            diag = torch.diagonal(Ltri, 0)
            diag_pos = torch.nn.functional.softplus(diag) + self.maha_eps
            Ltri = Ltri - torch.diag(diag) + torch.diag(diag_pos)  # 대각 교체

            # y = delta @ L  → d^2 = ||y||^2
            y  = torch.matmul(delta, Ltri)            # [B,L,H]
            d2 = (y*y).sum(dim=-1)                    # [B,L]
            d  = torch.sqrt(d2 + 1e-12)
            return d
    def _euclid_distance(self, u: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        u: [B,H], V: [B,L,H]  (정규화된 벡터 권장)
        반환: d in [B,L]  (각 히스토리 벡터와의 유클리디안 거리)
        """
        # V: [B,L,H], u: [B,H]
        B, L, H = V.shape

        # 각 히스토리 벡터에서 현재 벡터 u를 뺀 차이
        delta = V - u.unsqueeze(1)          # [B,L,H]

        # L2 norm: d^2 = ||delta||^2
        d2 = (delta * delta).sum(dim=-1)    # [B,L]
        d  = torch.sqrt(d2 + 1e-12)         # [B,L], 수치 안정성용 eps

        return d
    
    def _cos_distance(self, u: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        u : [B,H]
        V : [B,L,H]  (이미 normalize 되어 있다고 가정)
        반환: scalar in [B,1]
        - 각 히스토리와의 코사인 유사도 s_t를 시간 가중 평균내고
        - 1 - s_bar 로 distance-like 스칼라를 만든다.
        """
        B, L, H = V.shape

        # cos ∈ [-1,1]
        cos = (u.unsqueeze(1) * V).sum(dim=-1)            # [B,L]

        # s ∈ (0,1]
        s = ((cos + 1.0) * 0.5).clamp(1e-5, 1 - 1e-5)    # [B,L]

        # 시간 가중치 w_k (최근일수록 weight↑)
        k = torch.arange(1, L + 1, device=u.device, dtype=u.dtype)  # [L]
        # k = torch.arange(L - 1, -1, -1,device=d.device,dtype=d.dtype,)
        w = torch.exp(-k / self.decay_tau)
        w = w / (w.sum() + 1e-12)                                     # [L]

        # 가중 평균 유사도
        s_bar = (s * w.view(1, L)).sum(dim=1, keepdim=True)          # [B,1]

        # distance처럼 쓰고 싶으면 1 - s_bar
        scalar = 1.0 - s_bar                                         # [B,1]
        return scalar
        
    
    def _log_gain_from_hist(self, mxx_t, h_hist):
        """
        mxx_t: [B,H] (W_mx x_t)
        h_hist: [B,L,H] (t-1..t-L). None이면 log_gain=0 (gain=1).
        반환: log_gain[B,1], d_bar[B,1]
        """
        if h_hist is None or h_hist.numel() == 0:
            B = mxx_t.size(0)
            z = torch.zeros(B, 1, device=mxx_t.device, dtype=mxx_t.dtype)
            return z, z

        B, L, H = h_hist.shape
        # 과거 h 투영
        
        h_proj = self.w_mh_sim(h_hist.reshape(B*L, H)).reshape(B, L, H)

        # 정규화
        u = F.normalize(mxx_t, p=2, dim=-1, eps=self.eps)   # [B,H]
        V = F.normalize(h_proj, p=2, dim=-1, eps=self.eps)  # [B,L,H]
        # Mahalanobis 거리들
        d = self._maha_distance(u, V)                       # maha distance [B,L]
        # d = self._euclid_distance(u, V)
        # d = self._cos_distance(u, V)  # calar in [B,1]
        # 시간 가중 평균
        k = torch.arange(1, L+1, device=u.device, dtype=u.dtype)  # [L]
        w = torch.exp(-k / self.decay_tau); w = w / (w.sum() + 1e-12)
        d_bar = (d * w.view(1, L)).sum(dim=1, keepdim=True)       # [B,1]

        # 1→16→1 MLP 로 log_gain 생성 (초기 0 → gain=1)
        gain = self.gain_mlp(d_bar)    
        # i_sim = gain[:, 0:1]                 # [B,1]
        # f_sim = gain[:, 1:2] 
        # print(f"d_bar: {d_bar.mean().item():.4f}, i_sim: {i_sim.mean().item():.4f}, f_sim: {f_sim.mean().item():.4f}")
        return gain, d_bar
    
    def _log_gain_from_hist_multihead(self, mxx_t, h_hist):
        B, L, H = h_hist.shape
        nH, Hd = self.num_heads, self.Hd

        q = self.W_q(mxx_t).view(B, nH, Hd)                 # [B,nH,Hd]
        k = self.W_k(h_hist).view(B, L, nH, Hd).permute(0,2,1,3).contiguous()  # [B,nH,L,Hd]

        # (권장) normalize
        q = F.normalize(q, dim=-1, eps=self.eps)
        k = F.normalize(k, dim=-1, eps=self.eps)

        # ✅ Mahalanobis distance
        d = self._cos_distance_multihead(q, k)   # [B,nH,L]

        # time weighting
        age = torch.arange(L - 1, -1, -1,device=d.device,dtype=d.dtype,)
        w = torch.exp(-age / self.decay_tau)
        # w = torch.exp(-torch.arange(1, L+1, device=d.device, dtype=d.dtype) / self.decay_tau)
        
        w = w / (w.sum() + 1e-12)
        d_bar = (d * w.view(1,1,L)).sum(dim=-1, keepdim=True)  # [B,nH,1]
        d_bar = d_bar.mean(dim=-1, keepdim=True)  # [B,nH,1]
        log_gain = self.gain_mlp(d_bar)                     # [B,nH,1]

        return log_gain, d_bar


    # @torch.no_grad()
    def _sim_scalar(self, mxx_t, z_h):
        """[-] 유사도 s in (0,1]; log도메인에서 i게이트에 더할 수 있도록 반환."""
        zx = F.normalize(mxx_t, p=2, dim=-1, eps=self.eps)
        zh = F.normalize(z_h,   p=2, dim=-1, eps=self.eps)
        s  = (zx * zh).mean(dim=-1, keepdim=True)        # [-1,1]
        s  = ((s + 1.0) * 0.5)
        s = s.clamp(1e-5, 1-1e-5)          # (0,1]
        if self.gamma != 1.0:
            s = s.pow(self.gamma)
        return s

    def step(self, x_terms_t, mxx_t, xalpha_t, h_prev, c_prev, n_prev, m_prev, h_hist,
             use_exp_forget: bool = False):
        """
        x_terms_t: [B, 4H] = (W_x x_t)  (사전계산)
        mxx_t    : [B, H]  = (W_mx x_t) 정규화 전
        xalpha_t : [B, H]  = (x_proj_for_sim x_t)  (옵션, 여기서는 미사용)
        h_prev   : [B, H]
        c_prev   : [B, H]
        n_prev   : [B, H]  <-- 정규화 상태
        m_prev   : [B, H]  <-- 안정화 상태 (log스케일), 보통 0으로 시작
        반환: h_t, (c_t, n_t, m_t), aux
        """
        B, _ = x_terms_t.shape
        H = self.H
        nH, Hd = self.num_heads, self.Hd
        # h-경로 한 번에: [B,5H] -> [B,4H] (게이트용) + [B,H] (sim용)
        h_pack = self.W_hm(h_prev)                 # [B,5H]  4H 는 gate 용, 1H 는 sim 용
        h_terms_t, z_h = h_pack[:, :4*H], h_pack[:, 4*H:]  # split
        

        if self.mode == "vanila":
            gates = x_terms_t + h_terms_t              # [B,4H]   input 과 결합 (수학적으로 동치이면서 빠름)
            gates = gates + self.b_hh 
            i_pre, f_pre, g_pre, o_pre = torch.chunk(gates, 4, dim=-1)  # 각각 [B,H]

            # 후보입력 z_t
            z_t = torch.tanh(g_pre)                    # [B,H] # 임시 cell sta
            i = torch.sigmoid(i_pre)
            f = torch.sigmoid(f_pre)
            o = torch.sigmoid(o_pre)
            with torch.no_grad():
                s = self._sim_scalar(mxx_t, z_h)
            c_t = f * c_prev + i * z_t
            h_t = o * torch.tanh(c_t)

            # n,m은 안 씀 → 그대로 전달(또는 None)
            n_t = n_prev
            m_t = m_prev
            B = h_prev.size(0)
            s = torch.zeros(B, 1, device=h_prev.device, dtype=h_prev.dtype)
            aux = {"i_eff": i, "f_eff": f, "o": o, 's':s}
            
            return h_t, (c_t, n_t, m_t), aux
        
        elif self.mode == 'slstm':
            gates = x_terms_t + h_terms_t
            gates = gates + self.b_hh
            i_pre, f_pre, g_pre, o_pre = torch.chunk(gates, 4, dim=-1)

            i_pre = i_pre.view(B, nH, Hd)
            f_pre = f_pre.view(B, nH, Hd)
            g_pre = g_pre.view(B, nH, Hd)
            o_pre = o_pre.view(B, nH, Hd)

            c_prev_h = c_prev.view(B, nH, Hd)
            n_prev_h = n_prev.view(B, nH, Hd)
            m_prev_h = m_prev.view(B, nH, Hd)

            z_t_h = torch.tanh(g_pre)  # [B,nH,Hd]
            log_i_h = i_pre                          # i = exp(i_pre)
            log_f_h = F.logsigmoid(f_pre)            # f = sigmoid(f_pre)
            m_t_h = torch.maximum(log_f_h + m_prev_h, log_i_h)
            m_t_shift = m_t_h
            f_arg = (log_f_h + m_prev_h - m_t_shift).clamp(-10, 10)
            i_arg = (log_i_h - m_t_shift).clamp(-10, 10)

            f_eff_h = torch.exp(f_arg)
            i_eff_h = torch.exp(i_arg)
        else:
            
            gates = x_terms_t + h_terms_t              # [B,4H]   input 과 결합 (수학적으로 동치이면서 빠름)
            gates = gates + self.b_hh 
            i_pre, f_pre, g_pre, o_pre = torch.chunk(gates, 4, dim=-1)
            i_pre = i_pre.view(B, nH, Hd)
            f_pre = f_pre.view(B, nH, Hd)
            g_pre = g_pre.view(B, nH, Hd)
            o_pre = o_pre.view(B, nH, Hd)

            c_prev_h = c_prev.view(B, nH, Hd)
            n_prev_h = n_prev.view(B, nH, Hd)
            m_prev_h = m_prev.view(B, nH, Hd)

            # i_pre, f_pre, g_pre, o_pre = torch.chunk(gates, 4, dim=-1)  # 각각 [B,H] 기존 코드

            z_t = torch.tanh(g_pre)
            z_t_h   = z_t.view(B, nH, Hd)
            # --- 지수 게이팅: log 도메인에서 계산 ---
            # log_i = log i_t, log_f = log f_t
            log_i = i_pre                               # i_t = exp(i_pre). i pre 를 log 값으로 쓰겠다는 약속

            if use_exp_forget:
                log_f = f_pre                           # f_t = exp(f_pre)
            else:
                log_f = F.logsigmoid(f_pre)             # f_t = σ(f_pre) → log f = logσ  

            log_i_h = log_i.view(B, nH, Hd)
            log_f_h = log_f.view(B, nH, Hd)
            z_t_h   = z_t.view(B, nH, Hd)

            m_t_h = torch.maximum(log_f_h + m_prev_h, log_i_h)
            K = 1
            m_t_shift = m_t_h

            f_arg = (log_f_h + m_prev_h - m_t_shift).clamp(-10, 10)
            i_arg = (log_i_h - m_t_shift).clamp(-10, 10)
            
            f_eff_h = torch.exp(f_arg)   # [B,nH,Hd]
            i_eff_h = torch.exp(i_arg)   # [B,nH,Hd]  

            log_gain_h, d_bar_h = self._log_gain_from_hist_multihead(mxx_t, h_hist)  # [B,nH,1]

            gain_h = torch.exp(log_gain_h).clamp(0.5, 2.0)    
            i_eff_h = i_eff_h * gain_h
   
            if self.f_keep_floor is not None:
                f_eff_h = torch.clamp_min(f_eff_h, self.f_keep_floor)
            if self.io_gain_floor is not None:
                i_eff_h = torch.clamp_min(i_eff_h, self.io_gain_floor)


        c_t_h = f_eff_h * c_prev_h + i_eff_h * z_t_h         # [B,nH,Hd]
        n_t_h = f_eff_h * n_prev_h + i_eff_h                 # [B,H]


        o_t = torch.sigmoid(o_pre).view(B, nH, Hd)                  # [B,H]
        if self.gain_output:
            o_t = o_t * gain_h                       # output 게인 적용
        else:
            o_t = o_t

        h_tilde_h = c_t_h / (n_t_h + self.eps)               # [B,nH,Hd]
        h_t_h = o_t * h_tilde_h                              # [B,nH,Hd]

        h_t = h_t_h.reshape(B, nH * Hd)
        c_t = c_t_h.reshape(B, nH * Hd)
        n_t = n_t_h.reshape(B, nH * Hd)
        m_t = m_t_h.reshape(B, nH * Hd)

        aux = {
            "s": d_bar_h,                 # [B,nH,1]  (분석용)
            "i_eff": i_eff_h.reshape(B, nH * Hd),  # 기존 로깅 호환
            "f_eff": f_eff_h.reshape(B, nH * Hd),   
            "o": o_t.reshape(B, nH * Hd),
            "gain_head": gain_h.mean(dim = 2),        # [B,nH,1]
            "i_eff_head": i_eff_h.mean(dim = 2),      # [B,nH,Hd]
            "f_eff_head": f_eff_h.mean(dim = 2),      # [B,nH,Hd]
        }
        return h_t, (c_t, n_t, m_t), aux


class SurpriseScalarGateLSTMLayer_Fused(nn.Module):
    """
    - x-경로는 [B*T,·] 한 번에 계산해 캐시
    - h-경로의 두 matmul(W_h, W_mh)을 W_hm 하나로 합침
    - sLSTM 지수 게이팅 + 정규화(n) + 안정화(m) 포함
    """
    def __init__(self, input_size, hidden_size,
                gamma=1.0, use_alpha=False, d_max=0.3,
                f_keep_floor=0.05, io_gain_floor=0.40, eps=1e-6,
                use_random_bootstrap: bool = True,  # ⬅ 추가
                rand_bootstrap_scale: float = 0.5,    # ⬅ 추가(초기 랜덤 크기)
                num_heads = 1
                ):
        super().__init__()
        self.core = SurpriseScalarGateLSTMCellCore(
            input_size, hidden_size, gamma=gamma, use_alpha=use_alpha, d_max=d_max,
            f_keep_floor=f_keep_floor, io_gain_floor=io_gain_floor, eps=eps, mode = 'simlstm', num_heads = num_heads
        )
        ## 추가
        self.use_random_bootstrap = bool(use_random_bootstrap)
        self.rand_bootstrap_scale = float(rand_bootstrap_scale)

    def forward(self, x, h0=None, c0=None, n0=None, m0=None, use_exp_forget=False):
        # x: [B,T,D]
        B, T, D = x.shape
        H = self.core.H
        device, dtype = x.device, x.dtype

        # ---- 1) x-경로 사전계산 (벡터화) ----
        x2d = x.reshape(B*T, D)
        x_terms_all = self.core.W_x(x2d).reshape(B, T, 4*H)     # [B,T,4H]
        mxx_all     = self.core.W_mx(x2d).reshape(B, T, H)      # [B,T,H]
        xalpha_all  = self.core.x_proj_for_sim(x2d).reshape(B, T, H) if self.core.use_alpha else None

        # ---- 2) 초기 상태 ----
        h = torch.zeros(B, H, device=device, dtype=dtype) if h0 is None else h0
        c = torch.zeros(B, H, device=device, dtype=dtype) if c0 is None else c0
        n = torch.zeros(B, H, device=device, dtype=dtype) if n0 is None else n0   # 정규화 상태
        m = torch.zeros(B, H, device=device, dtype=dtype) if m0 is None else m0   # 안정화 상태(log 스케일)

        Hs, Cs, Ns, Ms, Ss, Ii, Ff, Gg = [], [], [], [], [], [], [], []
    
        ## 거리기반 hist 용 list 정의
        L = int(getattr(self.core, 'hist_len', 6))

        h_hist = torch.randn(B, L, H, device=device, dtype=dtype)
        h_hist = F.normalize(h_hist, p=2, dim=-1, eps=getattr(self.core, "eps", 1e-6))
        h_hist = h_hist * self.rand_bootstrap_scale  
        buf_idx = 0  

        # ---- 3) 재귀 루프 ----
        for t in range(T):
            x_terms_t = x_terms_all[:, t, :]             # [B,4H]
            mxx_t     = mxx_all[:, t, :]                 # [B,H]
            xalpha_t  = xalpha_all[:, t, :] if xalpha_all is not None else None
            ## hist
            h_hist_ordered = torch.cat([h_hist[:, buf_idx:], h_hist[:, :buf_idx]], dim=1)  # [B,L,H]
            
            h, (c, n, m), aux = self.core.step(
                x_terms_t, mxx_t, xalpha_t, h, c, n, m, use_exp_forget=use_exp_forget, h_hist = h_hist_ordered
            )
            h_hist[:, buf_idx] = h.detach()
            buf_idx = (buf_idx + 1) % L


            Hs.append(h); Cs.append(c); Ns.append(n); Ms.append(m); Ss.append(aux["s"]), Gg.append(aux["gain_head"])
            Ii.append(aux["i_eff"])   
            Ff.append(aux["f_eff"]) 


        Hs = torch.stack(Hs, dim=1)    # [B,T,H]
        Cs = torch.stack(Cs, dim=1)    # [B,T,H]
        Ns = torch.stack(Ns, dim=1)    # [B,T,H]
        Ms = torch.stack(Ms, dim=1)    # [B,T,H]
        Ss = torch.stack(Ss, dim=1)    # [B,T,1]
        Ii = torch.stack(Ii, dim=1)  # [B,T,H]   <<< 추가
        Ff = torch.stack(Ff, dim=1)
        Gg = torch.stack(Gg, dim=1) 

        # 마지막 상태와 부가 정보 반환
        last_states = {"h": h, "c": c, "n": n, "m": m}
        aux_out = {
            "s": Ss,
            "i_eff": Ii,     # <<< 추가
            "f": Ff,
            "gain_head": Gg,
        }
        return Hs, last_states, aux_out

class ManyToManyLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers, d_max=0.3, gamma=1.0, num_heads = 1):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.layers = nn.ModuleList([
            SurpriseScalarGateLSTMLayer_Fused(hidden_size, hidden_size, d_max=d_max, gamma=gamma, num_heads = num_heads)
            for _ in range(num_layers)
        ])
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h = self.input_proj(x)     # [B,T,H]
        for layer in self.layers:
            y, _, aux = layer(h)     # y: [B,T,H], A: [B,T,1] (원하면 로깅)
            h = h + y              # residual
        logits = self.fc(h)
        return logits, h, aux


class Vanila_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers, num_domains=2, grl_lambda=1, d_max = 1):
        super(Vanila_LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.input_projection = nn.Linear(input_size, hidden_size)

        self.lstm_layers = nn.ModuleList([
            nn.LSTM(hidden_size, hidden_size, batch_first=True)
            for _ in range(num_layers)
            
        ])
        self.fc = nn.Linear(hidden_size, output_size)
        #  GRL & 도메인 분류기

        self.projection_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size)
        )

    def forward(self, x):
        # LSTM processing
        residual = self.input_projection(x)
        for lstm in self.lstm_layers:
            lstm_out, _ = lstm(residual)
            residual = lstm_out + residual  # Residual connection
        
        # Task output
        out = self.fc(residual)

        projected = self.projection_layer(residual)
        return out, residual, projected# , domain_logits
    
class Vanila_GRU(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_layers,
    ):
        super(Vanila_GRU, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.input_projection = nn.Linear(input_size, hidden_size)

        self.gru_layers = nn.ModuleList([
            nn.GRU(hidden_size, hidden_size, batch_first=True)
            for _ in range(num_layers)
        ])

        self.fc = nn.Linear(hidden_size, output_size)

        self.projection_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size)
        )

    def forward(self, x):

        residual = self.input_projection(x)

        for gru in self.gru_layers:
            gru_out, _ = gru(residual)
            residual = gru_out + residual  # Residual connection

        out = self.fc(residual)

        projected = self.projection_layer(residual)

        return out, residual, projected
    
class SurpriseGRUCellCore(nn.Module):
    def __init__(self, input_size, hidden_size, hist_len=6,
                 decay_tau=1.0, eps=1e-6, num_heads=1):
        super().__init__()
        self.H = hidden_size
        self.D = input_size
        self.hist_len = hist_len
        self.decay_tau = decay_tau
        self.eps = eps
        self.num_heads = num_heads

        self.W_x = nn.Linear(input_size, 3 * hidden_size)
        self.W_h = nn.Linear(hidden_size, 3 * hidden_size, bias=False)

        self.W_mx = nn.Linear(input_size, hidden_size, bias=False)
        self.W_k = nn.Linear(hidden_size, hidden_size, bias=False)

        self.gain_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
            nn.Tanh()
        )

        nn.init.constant_(self.gain_mlp[2].weight, 0.0)
        nn.init.constant_(self.gain_mlp[2].bias, 0.0)

    def _hist_distance(self, mxx_t, h_hist):
        if h_hist is None or h_hist.numel() == 0:
            B = mxx_t.size(0)
            z = torch.zeros(B, 1, device=mxx_t.device, dtype=mxx_t.dtype)
            return z, z

        B, L, H = h_hist.shape

        q = F.normalize(mxx_t, p=2, dim=-1, eps=self.eps)
        k = self.W_k(h_hist.reshape(B * L, H)).reshape(B, L, H)
        k = F.normalize(k, p=2, dim=-1, eps=self.eps)

        cos = (q.unsqueeze(1) * k).sum(dim=-1)
        sim = ((cos + 1.0) * 0.5).clamp(1e-5, 1 - 1e-5)
        dist = 1.0 - sim

        w = torch.exp(
            -torch.arange(1, L + 1, device=mxx_t.device, dtype=mxx_t.dtype)
            / self.decay_tau
        )
        w = w / (w.sum() + 1e-12)

        d_bar = (dist * w.view(1, L)).sum(dim=1, keepdim=True)
        log_gain = self.gain_mlp(d_bar)

        return log_gain, d_bar

    def step(self, x_t, h_prev, h_hist):
        x_gates = self.W_x(x_t)
        h_gates = self.W_h(h_prev)

        x_r, x_z, x_n = torch.chunk(x_gates, 3, dim=-1)
        h_r, h_z, h_n = torch.chunk(h_gates, 3, dim=-1)

        r_t = torch.sigmoid(x_r + h_r)
        z_t = torch.sigmoid(x_z + h_z)

        n_t = torch.tanh(x_n + r_t * h_n)

        mxx_t = self.W_mx(x_t)
        log_gain, d_bar = self._hist_distance(mxx_t, h_hist)
        gain = torch.exp(log_gain).clamp(0.5, 2.0)

        # 핵심: surprise가 크면 현재 후보 n_t를 더 반영
        z_eff = (z_t / gain).clamp(0.01, 0.99)

        h_t = z_eff * h_prev + (1.0 - z_eff) * n_t

        aux = {
            "r": r_t,
            "z": z_t,
            "z_eff": z_eff,
            "gain": gain,
            "s": d_bar,
        }

        return h_t, aux

class SurpriseGRULayer(nn.Module):
    def __init__(self, input_size, hidden_size, hist_len=6, decay_tau=1.0):
        super().__init__()
        self.core = SurpriseGRUCellCore(
            input_size=input_size,
            hidden_size=hidden_size,
            hist_len=hist_len,
            decay_tau=decay_tau
        )

    def forward(self, x, h0=None):
        B, T, D = x.shape
        H = self.core.H
        device, dtype = x.device, x.dtype

        h = torch.zeros(B, H, device=device, dtype=dtype) if h0 is None else h0

        L = self.core.hist_len
        h_hist = torch.randn(B, L, H, device=device, dtype=dtype)
        h_hist = F.normalize(h_hist, p=2, dim=-1, eps=self.core.eps) * 0.5
        buf_idx = 0

        Hs, Rs, Zs, ZEffs, Gains, Ss = [], [], [], [], [], []

        for t in range(T):
            h_hist_ordered = torch.cat(
                [h_hist[:, buf_idx:], h_hist[:, :buf_idx]],
                dim=1
            )

            h, aux = self.core.step(x[:, t, :], h, h_hist_ordered)

            h_hist[:, buf_idx] = h.detach()
            buf_idx = (buf_idx + 1) % L

            Hs.append(h)
            Rs.append(aux["r"])
            Zs.append(aux["z"])
            ZEffs.append(aux["z_eff"])
            Gains.append(aux["gain"])
            Ss.append(aux["s"])

        out = torch.stack(Hs, dim=1)

        aux_out = {
            "r": torch.stack(Rs, dim=1),
            "z": torch.stack(Zs, dim=1),
            "z_eff": torch.stack(ZEffs, dim=1),
            "gain": torch.stack(Gains, dim=1),
            "s": torch.stack(Ss, dim=1),
        }

        return out, h, aux_out
    
class ManyToManySurpriseGRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers,
                 hist_len=6, decay_tau=1.0):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)

        self.layers = nn.ModuleList([
            SurpriseGRULayer(hidden_size, hidden_size,
                             hist_len=hist_len,
                             decay_tau=decay_tau)
            for _ in range(num_layers)
        ])

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h = self.input_proj(x)

        for layer in self.layers:
            y, _, aux = layer(h)
            h = h + y

        logits = self.fc(h)
        return logits, h, aux