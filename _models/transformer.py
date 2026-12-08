import torch
import torch.nn as nn
import math
from transformers import LongformerConfig, LongformerModel

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, dropout=0.1, max_len=10000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Add batch dimension
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(CustomTransformerEncoderLayer, self).__init__()

        
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.feature_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # Self-attention
        attn_output, _= self.self_attn(
            src, src, src, 
            attn_mask=src_mask, 
            key_padding_mask=src_key_padding_mask, need_weights=False
        )
        src = src + self.dropout(attn_output)
        src = self.norm1(src)

        # Feed-forward
        ff_output = self.feed_forward(src)
        src = src + self.dropout(ff_output)
        src = self.norm2(src)

        return src, None
    

class TransformerEncoderOnly(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_dim, num_layers, output_dim, dropout=0.1):
        super(TransformerEncoderOnly, self).__init__()

        # self.feature_attention = FeatureAttention(input_dim)
        self.embed_dim = embed_dim

        # Input embedding layer
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim, dropout)

        # Transformer encoder layers
        self.layers = nn.ModuleList([
            CustomTransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout) 
            for _ in range(num_layers)
        ])

        # Fully connected output layer
        self.fc = nn.Linear(embed_dim, output_dim)

    def generate_causal_mask(self, seq_len):
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        return mask

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # Embed input and add positional encoding
        seq_len = src.size(1) 
        causal_mask = self.generate_causal_mask(seq_len).to(src.device)
        # src, feature_attention_weights = self.feature_attention(src)
        
        src = self.embedding(src)
        src = self.positional_encoding(src)

        # Pass through transformer encoder layers
        # attn_weights_list = []
        for layer in self.layers:
            src, _ = layer(src, src_mask= causal_mask, src_key_padding_mask = src_key_padding_mask)
            # attn_weights_list.append(attn_weights)

        # Output layer
        output = self.fc(src)

        return output, src


##  Longformer

class LocalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, window_size, dropout=0.1):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def _shift(self, x, offset):
        # x: [B, H, T, D]
        B, H, T, D = x.shape
        shifted = torch.zeros_like(x)

        if offset < 0:
            shifted[:, :, -offset:, :] = x[:, :, :T + offset, :]
        elif offset > 0:
            shifted[:, :, :T - offset, :] = x[:, :, offset:, :]
        else:
            shifted = x

        return shifted

    def _shift_mask(self, mask, offset):
        # mask: [B, T], True = valid
        B, T = mask.shape
        shifted = torch.zeros_like(mask)

        if offset < 0:
            shifted[:, -offset:] = mask[:, :T + offset]
        elif offset > 0:
            shifted[:, :T - offset] = mask[:, offset:]
        else:
            shifted = mask

        return shifted

    def forward(self, x, padding_mask=None):
        # x: [B, T, D]
        B, T, D = x.shape

        if padding_mask is None:
            valid_mask = torch.ones(B, T, device=x.device, dtype=torch.bool)
        else:
            # padding_mask: True = padding
            valid_mask = ~padding_mask

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = []
        values = []

        for offset in range(-self.window_size, self.window_size + 1):
            k_shift = self._shift(k, offset)
            v_shift = self._shift(v, offset)

            score = (q * k_shift).sum(dim=-1) / math.sqrt(self.head_dim)

            key_valid = self._shift_mask(valid_mask, offset)
            score = score.masked_fill(~key_valid[:, None, :], -1e4)

            scores.append(score)
            values.append(v_shift)

        scores = torch.stack(scores, dim=-1)      # [B, H, T, 2w+1]
        values = torch.stack(values, dim=-2)      # [B, H, T, 2w+1, Dh]

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = (attn.unsqueeze(-1) * values).sum(dim=-2)
        out = out.transpose(1, 2).contiguous().view(B, T, D)

        out = self.out_proj(out)

        out = out * valid_mask.unsqueeze(-1).float()

        return out, attn
    
class LongformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, window_size, dim_ff=256, dropout=0.1):
        super().__init__()

        self.attn = LocalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_size=window_size,
            dropout=dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        attn_out, attn = self.attn(x, padding_mask=padding_mask)
        x = self.norm1(x + self.dropout(attn_out))

        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))

        return x, attn
    
    
class CausalLocalSelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads=4, window_size=64, dropout=0.1):
        super().__init__()
        assert hidden_size % num_heads == 0

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.window_size = window_size

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        x: [B, T, H]
        mask: [B, T], 1 = valid, 0 = padding
        """

        B, T, H = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # [B, heads, T, T]
        attn_scores = torch.matmul(q, k.transpose(-2, -1))
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        idx = torch.arange(T, device=x.device)

        # causal: j <= i
        causal_mask = idx.view(T, 1) >= idx.view(1, T)

        # local window: i - j < window_size
        local_mask = (idx.view(T, 1) - idx.view(1, T)) < self.window_size

        full_mask = causal_mask & local_mask  # [T, T]

        attn_scores = attn_scores.masked_fill(
            ~full_mask.view(1, 1, T, T),
            float("-1e4")
        )

        if mask is not None:
            key_mask = mask.view(B, 1, 1, T).bool()
            attn_scores = attn_scores.masked_fill(~key_mask, float("-inf"))

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).contiguous().view(B, T, H)
        out = self.out_proj(out)

        if mask is not None:
            out = out * mask.unsqueeze(-1).float()

        return out, attn_probs


class CausalLongformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads=4, window_size=64, dropout=0.1):
        super().__init__()

        self.attn = CausalLocalSelfAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            window_size=window_size,
            dropout=dropout,
        )

        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None):
        attn_out, attn_probs = self.attn(x, mask=mask)
        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        if mask is not None:
            x = x * mask.unsqueeze(-1).float()

        return x, attn_probs


class EHRLongformerEncoderOnly(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=128,
        output_size=1,
        num_layers=2,
        num_heads=4,
        window_size=64,
        dropout=0.1,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_size, hidden_size)

        self.layers = nn.ModuleList([
            CausalLongformerBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                window_size=window_size,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, mask=None):
        """
        x: [B, T, D]
        mask: [B, T], True/1 = valid, False/0 = padding
        """

        h = self.input_proj(x)

        attn_list = []

        for layer in self.layers:
            h, attn = layer(h, mask=mask)
            attn_list.append(attn)

        output = self.fc(h)

        aux = {
            "attn": attn_list,
            "mask": mask,
        }

        return output, h, aux
    


import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PatchTSTConfig, PatchTSTModel


class PatchTSTEarlyPrediction(nn.Module):
    """
    Input:
        x:    [B, T, F]
        mask: [B, T]  1=valid, 0=padding

    Output:
        logits: [B, T]
        vector: [B, T, D]
        aux: dict
    """

    def __init__(
        self,
        input_size,
        context_length=8192,
        patch_length=64,
        patch_stride=16,
        d_model=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        dropout=0.1,
    ):
        super().__init__()

        self.input_size = input_size
        self.context_length = context_length
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        self.d_model = d_model

        config = PatchTSTConfig(
            num_input_channels=input_size,
            context_length=context_length,
            patch_length=patch_length,
            patch_stride=patch_stride,
            d_model=d_model,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            dropout=dropout,
            prediction_length=1,
        )

        self.encoder = PatchTSTModel(config)

        self.time_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _pad_or_truncate(self, x, mask):
        """
        PatchTST는 config.context_length를 기준으로 동작하므로
        batch마다 T가 달라도 여기서 context_length로 맞춘다.
        """
        B, T, F_dim = x.shape
        L = self.context_length

        if T > L:
            x = x[:, -L:, :]
            mask = mask[:, -L:]
        elif T < L:
            pad_len = L - T
            x = F.pad(x, (0, 0, 0, pad_len), value=0.0)
            mask = F.pad(mask, (0, pad_len), value=0)

        return x, mask

    def forward(self, x, mask=None):
        """
        x: [B, T, F]
        mask: [B, T]
        """
        B, T_original, F_dim = x.shape

        if mask is None:
            mask = torch.ones(B, T_original, device=x.device, dtype=torch.bool)
        else:
            mask = mask.bool()

        x, mask_fixed = self._pad_or_truncate(x, mask)

        observed_mask = mask_fixed.unsqueeze(-1).expand_as(x).bool()

        outputs = self.encoder(
            past_values=x,
            past_observed_mask=observed_mask,
            return_dict=True,
        )

        h = outputs.last_hidden_state

        # HF 버전에 따라 shape이 다를 수 있어서 방어적으로 처리
        # 보통 PatchTST hidden은 patch/channel 축 representation이다.
        if h.dim() == 4:
            # expected example: [B, F, P, D] or [B, P, F, D]
            if h.shape[1] == self.input_size:
                h = h.mean(dim=1)      # [B, P, D]
            elif h.shape[2] == self.input_size:
                h = h.mean(dim=2)      # [B, P, D]
            else:
                h = h.mean(dim=1)      # fallback
        elif h.dim() == 3:
            # [B, P, D]라고 가정
            pass
        else:
            raise RuntimeError(f"Unexpected PatchTST hidden shape: {h.shape}")

        # patch-level representation -> timestep-level representation
        h_time = h.transpose(1, 2)  # [B, D, P]
        h_time = F.interpolate(
            h_time,
            size=self.context_length,
            mode="linear",
            align_corners=False,
        )
        h_time = h_time.transpose(1, 2)  # [B, L, D]

        logits = self.time_head(h_time).squeeze(-1)  # [B, L]

        # 원래 batch 길이로 다시 잘라줌
        if T_original <= self.context_length:
            logits = logits[:, :T_original]
            h_time = h_time[:, :T_original, :]
        else:
            # truncate한 경우 마지막 context_length 구간만 예측
            logits = logits
            h_time = h_time

        return logits, h_time, {
            "mask": mask_fixed,
            "patch_hidden": h,
        }