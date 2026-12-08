import torch
import torch.nn as nn

class RETAIN_GRU(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(RETAIN_GRU, self).__init__()
        self.hidden_dim = hidden_dim
        
        # GRU Weight Matrices
        self.W = nn.Linear(input_dim, 3 * hidden_dim, bias=True)  # W for input
        self.U = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)  # U for hidden state

    def forward(self, x, h0=None):
        batch_size, seq_len, _ = x.shape  # (batch, seq_len, input_dim)

        if h0 is None:
            h0 = torch.zeros(batch_size, self.hidden_dim, device=x.device)  # 초기 hidden state

        h = h0  # (batch, hidden_dim)
        outputs = []

        for t in range(seq_len):
            Wx = self.W(x[:, t, :])  # (batch, 3 * hidden_dim)
            Uh = self.U(h)  # (batch, 3 * hidden_dim)
            
            # Gate calculations
            r, z, h_tilde = torch.chunk(Wx + Uh, 3, dim=1)  # (batch, hidden_dim)씩 3개로 분할
            r = torch.sigmoid(r)
            z = torch.sigmoid(z)
            h_tilde = torch.tanh(h_tilde + r * Uh[:, self.hidden_dim * 2:])

            # Hidden state update
            h = z * h + (1 - z) * h_tilde

            outputs.append(h.unsqueeze(1))  # (batch, 1, hidden_dim)
        return torch.cat(outputs, dim=1), h



class RETAIN(nn.Module):
    def __init__(self, input_dim, hidden_dim = 128, hidden_dim_alpha= 128, hidden_dim_beta = 128, output_dim = 1):
        super(RETAIN, self).__init__()

        # Embedding layer
        self.embedding = nn.Linear(input_dim, hidden_dim)  

        # Reverse GRU layers
        self.rnn_alpha = RETAIN_GRU(hidden_dim, hidden_dim_alpha)
        self.rnn_beta = RETAIN_GRU(hidden_dim, hidden_dim_beta)

        # Attention Weights
        self.alpha_fc = nn.Linear(hidden_dim_alpha, 1)  # α 계산
        self.beta_fc = nn.Linear(hidden_dim_beta, hidden_dim)  # β 계산

        # Output layer
        self.output_fc = nn.Linear(hidden_dim, output_dim)  # 최종 예측

        self.l2_alpha = 1e-3
        self.l2_beta = 1e-3
        self.l2_output = 1e-3
        self.l2_output = 1e-3


    def forward(self, x, y_true=None):

        """
        x: (batch, time, num_features)

        """

        # (1) Reverse Time: 입력을 시간 축 기준으로 뒤집음
        v = self.embedding(x)
        x_reverse = torch.flip(v, [1])

        # (2) RNN 계산 (양방향 X, 단방향)
        h_alpha, _ = self.rnn_alpha(x_reverse)  # (batch, time, hidden_dim_alpha)
        h_beta, _ = self.rnn_beta(x_reverse)    # (batch, time, hidden_dim_beta)
        
        # (3) 다시 원래 순서로 되돌림
        h_alpha = torch.flip(h_alpha, [1])
        h_beta = torch.flip(h_beta, [1])

        # (4) α, β 계산
        alpha = torch.softmax(self.alpha_fc(h_alpha).squeeze(-1), dim=1)  # (batch, time)
        beta = torch.tanh(self.beta_fc(h_beta))  # (batch, time, hidden_dim)


        # (5) Context Vector 계산: c_t = sum( α_t * β_t * v_t )
        context = torch.cumsum(alpha.unsqueeze(-1) * beta * v, dim=1)  # (batch, time, hidden_dim)
        print(context.shape)
        
        # (6) 최종 예측
        y_pred = torch.sigmoid(self.output_fc(context))  # (batch, time)

        # mask = (y_true >= 0)
        # mask = mask.transpose(0, 1)
        # y_true = y_true.transpose(0, 1)

        # output = output[mask]
        # y_true = y_true[mask]

        # # BCE Loss
        # log_eps = 1e-8  # 작은 값 추가하여 log(0) 방지
        # bce_loss = -(y_true * torch.log(y_pred + log_eps) + (1 - y_true) * torch.log(1 - y_pred + log_eps)).mean()

        # # L2 Regularization
        # l2_reg = self.l2_output * torch.sum(self.output_fc.weight ** 2) + \
        #         self.l2_alpha * torch.sum(self.alpha_fc.weight ** 2) + \
        #         self.l2_beta * torch.sum(self.beta_fc.weight ** 2)

        # loss = bce_loss + l2_reg

        return y_pred
    