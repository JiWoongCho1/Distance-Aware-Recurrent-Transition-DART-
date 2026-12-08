import torch
import torch.nn as nn

class ManyToManyRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers):
        super(ManyToManyRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.input_projection = nn.Linear(input_size, hidden_size)

        self.rnn_layers = nn.ModuleList([
            nn.RNN(hidden_size, hidden_size, batch_first=True)
            for _ in range(num_layers)
        ])

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 입력 크기 변환
        residual = self.input_projection(x)

        # RNN 레이어 + Residual 연결
        for rnn in self.rnn_layers:
            rnn_out, _ = rnn(residual)  # RNN 레이어 출력
            # print(rnn_out.size())
            residual = rnn_out + residual  # Shortcut connection
        
        # 최종 출력
        out = self.fc(residual)
        return out