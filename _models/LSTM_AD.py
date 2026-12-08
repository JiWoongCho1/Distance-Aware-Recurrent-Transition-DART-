import torch
import torch.nn as nn

class Encoder(nn.Module):

    def __init__(self, args):
        super(Encoder, self).__init__()
        self.hidden_size = args.hidden_size
        self.num_layers = args.num_layers
        self.dropout = args.dropout
        self.lstm = nn.LSTM(args.input_size, args.hidden_size, args.num_layers, batch_first=True,
                            dropout=args.dropout, bidirectional=False)
        
    def forward(self, x):
        _, (hidden, cell) = self.lstm(x)  # out: tensor of shape (batch_size, seq_length, hidden_size)

        return (hidden, cell)
    

class Decoder(nn.Module):
    def __init__(self, args):
        super(Decoder, self).__init__()
        self.hidden_size = args.hidden_size
        self.output_size = args.output_size
        self.num_layers = args.num_layers
        self.dropout = args.dropout
    
        self.lstm = nn.LSTM(args.input_size, args.hidden_size, args.num_layers, batch_first=True,
                            dropout=args.dropout, bidirectional=False)
        self.fc = nn.Linear(args.hidden_size, args.output_size)
        self.relu = nn.ReLU()

    def forward(self, x, hidden):
        outputs, (hidden, cell) = self.lstm(x, hidden)
        pred = self.fc(outputs)
        # pred = self.relu(pred) 
        return pred, (hidden, cell)



class LSTMAutoEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.encoder = Encoder(args)
        self.decoder = Decoder(args)
        self.input_size  = args.input_size
        self.output_size = args.output_size

    def forward(self, x, teacher_forcing_ratio: float = 0.0):
        """
        x: (B, L, N)
        TF=0.0  -> autoregressive 
        TF>0.0  -> 일부 확률로 역순 정답을 디코더 입력에 사용 (논문식 TF)
        """
        B, L, N = x.shape
        device, dtype = x.device, x.dtype

        # 1) 인코더 상태
        hidden = self.encoder(x)   # (h_E, c_E)

        # 2) 역순 정답
        inv = torch.arange(L-1, -1, -1, device=device) # e.g., L-1, L-2 ..., 0
        x_rev = x.index_select(1, inv)                 # 시퀀스 순서 뒤집음

        if self.training and teacher_forcing_ratio > 0.0:
            # ----- Teacher Forcing 경로 -----
            # SOS(시작 토큰) + 역순 정답(마지막 하나 뺀 것)을 입력
            SOS = torch.zeros(B, 1, N, dtype=dtype, device=device)
            dec_in = torch.cat([SOS, x_rev[:, :-1, :]], dim=1)  # (B, L, N)
            pred_rev, _ = self.decoder(dec_in, hidden)          # 한 번에 L스텝 처리
            # pred_rev는 역순. 원래 순서로 뒤집어 반환
            pred = pred_rev.index_select(1, inv)                # (B, L, N)
            return pred

        else:
            # ----- Autoregressive 경로 -----
            preds = []
            inp = torch.zeros(B, 1, N, dtype=dtype, device=device)  # 첫 스텝 입력 = 0
            h, c = hidden
            for _ in range(L):
                y, (h, c) = self.decoder(inp, (h, c))   # y: (B,1,N)
                preds.append(y)
                inp = y                                 # 다음 입력 = 직전 예측
            pred_rev = torch.cat(preds, dim=1)          # (B, L, N)
            pred = pred_rev.index_select(1, inv)        # 정순으로 변환
            return pred