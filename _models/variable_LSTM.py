import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

## 모델 코드

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class VariableCausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, groups=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.padding,
            dilation=dilation,
            groups=groups,
            bias = False
        )


    def forward(self, x):
        # print(f'padding : {self.padding}')
        # print(f'input size : {x.size()}')
        out = self.conv(x)
        # print(f"Output before truncation: {out.shape}")
        out = out[:, :, : -self.padding]
        # print(f"Output after truncation: {out.shape}")  # 최종 크기
        return out
    
class TemporalCausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, groups=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups
        )


    def forward(self, x):
        out = self.conv(x)
        out = out[:, :, : -self.conv.padding[0]]
        return out


class MyManyToManyLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers, attention_ema = True, alpha = 0.2, conv = True, Time_attention = False, k = None, use_norm = False, pre_softmax = True, norm_type = None, attention_type = None):
        super(MyManyToManyLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.feature_num = input_size
        self.num_layers = num_layers
        self.conv = conv
        self.in_channel = 5 if self.conv else 1
        self.alpha = alpha
        self.attention_ema = attention_ema
        # self.input_projection = nn.Linear(input_size, hidden_size)
        self.input_projection_ce = nn.Linear(input_size, hidden_size)
        self.input_projection_cl = nn.Linear(input_size + 1, hidden_size)

        self.input_copy_key = nn.Linear(self.in_channel, hidden_size)
        self.input_copy_value = nn.Linear(self.in_channel, hidden_size)
        self.attention_W = nn.Linear(hidden_size, 1)
        self.Time_attention = Time_attention
        self.alpha_W = nn.Linear(hidden_size, 1)
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(hidden_size, hidden_size, batch_first=True)
            for _ in range(num_layers)
        ])

        self.lstm_layers2 = nn.ModuleList([
            nn.LSTM(hidden_size, hidden_size, batch_first=True)
            for _ in range(num_layers)
        ])

        # 출력 레이어
        self.fc = nn.Linear(hidden_size, output_size)

        # kernel_sizes = [8, 8, 8, 8]
        # dilations = [1]
        kernel_sizes = [4, 8, 12, 24]
        dilations = [1, 1, 1, 1]
        self.var_causal_convs = nn.ModuleList([
            VariableCausalConv1d(self.feature_num, self.feature_num, kernel_size=k, dilation=d, groups=self.feature_num)
            for k, d in zip(kernel_sizes, dilations)
        ])

        self.k = k
        d = 1
        self.tem_causal_convs = TemporalCausalConv1d(self.feature_num, self.feature_num, kernel_size=k, dilation=1, groups=self.feature_num)
        self.use_norm = use_norm
        if self.use_norm:
            self.norm_layer = nn.LayerNorm(self.feature_num)
        self.norm_layer2 = nn.LayerNorm(self.feature_num)
        self.norm_layer3 = nn.LayerNorm(self.hidden_size)
        self.pre_softmax = pre_softmax
        self.norm_type = norm_type
        self.attention_type = attention_type


    def forward(self, x, mode = 'CE'):
        
        # residual = self.input_projection(x)
        if mode == 'CL':
            assert label is not None, "CL mode requires label"
            label = label.unsqueeze(-1).float()  # (B, T, 1)
            x = torch.cat([x, label], dim=-1)   # (B, T, D+1)
            residual = self.input_projection_cl(x)  # (B, T, H)
        else:
            residual = self.input_projection_ce(x)  # (B, T, H)

        if self.conv:

            x = x.transpose(1, 2)

            conv_outputs = [conv(x) for conv in self.var_causal_convs]
            convx = torch.stack([x] + conv_outputs, dim=-1)
            convx = convx.transpose(1, 2)

        else:
            convx = x
            convx = convx.unsqueeze(-1)

        copy_x_key = self.input_copy_key(convx)  ## B x T x N x D
        copy_x_value = self.input_copy_value(convx) ## B x T x N x D
    
        for lstm in self.lstm_layers:
            lstm_out, _ = lstm(residual)  
            residual = self.norm_layer3(lstm_out + residual)  # B x T x D

        if self.attention_type == 'add':
            tanh_residual = torch.tanh(residual.unsqueeze(2) + copy_x_key)  ## B x T x N x D
            attention_scores = self.attention_W(tanh_residual)  ## B x T x N x 1

        elif self.attention_type == 'dot':
            attention_scores = self.norm_layer2(torch.einsum( "b t d, b t n d -> b t n", residual, copy_x_key))

            # print(f'residual max : {torch.max(residual)}, min : {torch.min(residual)}')
            # print(f'copy_x_key min : {torch.max(copy_x_key)}, min : {torch.min(copy_x_key)}')
            # print("Max attention scores:", torch.max(attention_scores))
            # print("Min attention scores:", torch.min(attention_scores))


        if self.pre_softmax:
            attention_weights = torch.softmax(attention_scores, dim=2).squeeze(-1)  ## (B, T, N)

        else:
            attention_weights = attention_scores.squeeze(-1)
        
        if self.attention_ema and not self.Time_attention:
            ema_attention_weights = torch.zeros_like(attention_weights)  # 초기값 0으로 설정
            
            for t in range(attention_weights.shape[1]):  # Time-step 순회
                if t == 0:
                    ema_attention_weights[:, t] = attention_weights[:, t]  # 첫 번째 시점은 그대로 사용
                else:
                    ema_attention_weights[:, t] = (
                        self.alpha * ema_attention_weights[:, t - 1] + (1 - self.alpha) * attention_weights[:, t]
                    )

        elif self.attention_ema and self.Time_attention:
            ## causal conv 적용
            if self.use_norm:
                ema_attention_weights= self.norm_layer(self.tem_causal_convs(attention_weights.transpose(1, 2)).transpose(1, 2))
                if self.norm_type == 'softmax':
                    ema_attention_weights = torch.softmax(ema_attention_weights, dim = -1)   
                elif self.norm_type == 'tanh':
                    ema_attention_weights = torch.tanh(ema_attention_weights)    
                # elif self.norm_type == 'relu':
                #     ema_attention_weights = torch.relu(self.tem_causal_convs(attention_weights.transpose(1, 2)).transpose(1, 2))
                else:
                    ema_attention_weights = ema_attention_weights
            else:
                if self.norm_type == 'softmax':
                    ema_attention_weights = torch.softmax(self.tem_causal_convs(attention_weights.transpose(1, 2)).transpose(1, 2), dim = -1)   
                elif self.norm_type == 'tanh':
                    ema_attention_weights = torch.tanh(self.tem_causal_convs(attention_weights.transpose(1, 2)).transpose(1, 2))    
                # elif self.norm_type == 'relu':
                #     ema_attention_weights = torch.relu(self.tem_causal_convs(attention_weights.transpose(1, 2)).transpose(1, 2))
                else:
                    ema_attention_weights = self.tem_causal_convs(attention_weights.transpose(1, 2)).transpose(1, 2)

            ## 각 시점 간 self attention code
            # scores = torch.matmul(residual.squeeze(2), residual2.transpose(1, 2)) / np.sqrt(residual.shape[2])  # (T, T)
            # T = scores.shape[1]  # 시퀀스 길이

            # mask = torch.triu(torch.ones(T, T), diagonal=1).bool().to(scores.device)  # 상삼각 행렬

            # scores = scores.masked_fill(mask, -float('inf'))  # 미래 시점 차단
            # alpha_t = torch.softmax(scores, dim=-1)

            # ema_attention_weights = torch.matmul(alpha_t, attention_weights)          ## B x T x N
            # ema_attention_weights = torch.softmax(ema_attention_weights, dim = 2)
            alpha_t = None
            

        ema_attention_weights = ema_attention_weights.squeeze(-1)  ## (B X T X N)
        # print(f'ema_attention_weights.size() : {ema_attention_weights.size()}')
        time = ema_attention_weights.shape[1]
        new_ema_attention_weights = rearrange(ema_attention_weights, 'b t n -> (b t) n')
        copy_x_value = rearrange(copy_x_value, 'b t n d -> (b t) n d')


        weighted_sum = torch.einsum('b n d, b n -> b d', copy_x_value, new_ema_attention_weights) ## (T x N x D) * (T x N x 1)      
        weighted_sum = rearrange(weighted_sum, '(b t) d -> b t d', t = time) 
            
        out = self.fc(weighted_sum)
        out = out.squeeze(-1)
        if not self.Time_attention:
            alpha_t = None
        
        return out, ema_attention_weights, alpha_t, weighted_sum
    