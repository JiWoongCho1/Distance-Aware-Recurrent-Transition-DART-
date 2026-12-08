import torch
import torch.nn as nn

from .encoder import Encoder, EncoderLayer, ConvLayer
from .attn import FullAttention, ProbAttention, AttentionLayer
from .embed import DataEmbedding

class InformerEncoderOnly(nn.Module):
    """
    Encoder-only Informer for causal (no-future) EHR setting.

    Outputs:
      - if return_seq=True: [B, L, c_out]  (time-wise predictions)
      - else:              [B, c_out]     (last-step prediction)
    """
    def __init__(
        self,
        enc_in,
        c_out,
        seq_len=None,          # kept for interface compatibility; not used directly
        factor=5,
        d_model=512,
        n_heads=8,
        e_layers=3,
        d_ff=512,
        dropout=0.0,
        attn="prob",
        embed="fixed",
        freq="h",
        activation="gelu",
        output_attention=False,
        distil=False,
        return_seq=True,      # <-- 중요: 시퀀스 전체 예측 vs last-step 예측
        device=torch.device("cuda:0"),
    ):
        super().__init__()
        self.output_attention = output_attention
        self.return_seq = return_seq

        # Embedding (encoder only)
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout, use_time_mark=False)

        # Attention choice
        Attn = ProbAttention if attn == "prob" else FullAttention

        # Encoder (CAUSAL!)
        # Attn(True, ...) => mask_flag=True so TriangularCausalMask/ProbMask get applied
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        Attn(True, factor, attention_dropout=dropout, output_attention=output_attention),
                        d_model,
                        n_heads,
                        mix=False,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            [ConvLayer(d_model) for _ in range(e_layers - 1)] if distil else None,
            norm_layer=nn.LayerNorm(d_model),
        )

        # Head
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x_enc, x_mark_enc, enc_self_mask=None, src_key_padding_mask=None):
        """
        x_enc:      [B, L, enc_in]
        x_mark_enc: [B, L, ?]  (depends on embed/freq; can be time features)
        """
        enc_out = self.enc_embedding(x_enc, x_mark_enc)          # [B, L, d_model]
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask, src_key_padding_mask=src_key_padding_mask)  # [B, L, d_model]

        out = self.projection(enc_out)                           # [B, L, c_out]

        if not self.return_seq:
            out = out[:, -1, :]                                  # [B, c_out]

        if self.output_attention:
            return out, attns
        return out, enc_out