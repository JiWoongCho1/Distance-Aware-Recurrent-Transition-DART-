import torch
import torch.nn as nn
import math


## batch size, timestep, feature 형태를 처리하기 위한 class
class TimeDistributed(nn.Module):
    def __init__(self, module, batch_first = True):
        super(TimeDistributed, self).__init__()
        self.module = module
        self.batch_first = batch_first

    def forward(self, x):

        if len(x.size()) <= 2:
            return self.module(x)
        
        x_reshape = x.contiguous().view(-1, x.size(-1))
        y = self.module(x_reshape)

        if self.batch_first:
            y = y.contiguous().view(x.size(0), -1, y.size(-1))
        else:
            y = y.view(-1, x.size(1), y.size(-1))

        return y
    

class GLU(nn.Module):
    def __init__(self, input_size):
        super().__init__()

        self.fc1 = nn.Linear(input_size, input_size)
        self.fc2 = nn.Linear(input_size, input_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        sig = self.sigmoid(self.fc1(x))
        x = self.fc2(x)

        return torch.mul(sig, x)
    

class GatedResidualNetwork(nn.Module):
    def __init__(self, input_size, hidden_state_size, output_size, dropout, hidden_context_size = None, batch_first = True):
        super(GatedResidualNetwork, self).__init__()
        self.input_size = input_size
        self.hidden_state_size = hidden_state_size
        self.output_size = output_size
        self.dropout = dropout
        self.hidden_context_size = hidden_context_size

        if self.input_size != self.output_size:
            self.skip_layer = TimeDistributed(nn.Linear(self.input_size, self.output_size))
        self.fc1 = TimeDistributed(nn.Linear(self.input_size, self.hidden_state_size))
        self.elu1 = nn.ELU()

        if self.hidden_context_size is not None:
            self.context = TimeDistributed(nn.Linear(self.hidden_context_size, self.hidden_state_size), batch_first = batch_first)
        self.fc2 = TimeDistributed(nn.Linear(self.hidden_state_size, self.output_size), batch_first = batch_first)    
        self.elu2 = nn.ELU()

        self.dropout = nn.Dropout(dropout)
        self.bn = TimeDistributed(nn.BatchNorm1d(self.output_size), batch_first = batch_first)
        self.gate = TimeDistributed(GLU(self.output_size), batch_first = batch_first)

    def forward(self, x, context = None):
        
        if self.input_size != self.output_size:
            residual = self.skip_layer(x)
        else:
            residual = x

        x = self.fc1(x)
        if context is not None:
            context = self.context(context) ## demographic data
            x = x + context
        x = self.elu1(x)

        x = self.fc2(x)
        x = self.dropout(x)
        x = self.gate(x)
        x = x + residual
        x = self.bn(x)

        return x
    

class PositionalEncoder(torch.nn.Module):
    def __init__(self, d_model, max_seq_len=160):
        super().__init__()
        self.d_model = d_model
        pe = torch.zeros(max_seq_len, d_model)
        for pos in range(max_seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = \
                    math.sin(pos / (10000 ** ((2 * i) / d_model)))
                pe[pos, i + 1] = \
                    math.cos(pos / (10000 ** ((2 * (i + 1)) / d_model)))
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        with torch.no_grad():
            x = x * math.sqrt(self.d_model)
            seq_len = x.size(0)
            pe = self.pe[:, :seq_len].view(seq_len,1,self.d_model)
            x = x + pe
            return x
        

class VariableSelectionNetwork(nn.Module):
    def __init__(self, input_size, num_inputs, hidden_size, dropout, context = None):
        '''
        input size : embedding size
        num_inputs : number of features
        hidden_size : hidden size
        dropout : dropout rate
        context : demographic data

        '''
        super(VariableSelectionNetwork, self).__init__()
        self.input_size = input_size
        self.num_inputs = num_inputs
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.context = context

        if self.context is not None:
            self.flattened_grn = GatedResidualNetwork(self.num_inputs*self.input_size, self.hidden_size, self.num_inputs, self.dropout, self.context)
        else:
            self.flattened_grn = GatedResidualNetwork(self.num_inputs*self.input_size, self.hidden_size, self.num_inputs, self.dropout)
        
        self.single_variable_grns = nn.ModuleList()
        for _ in range(self.num_inputs):
            self.single_variable_grns.append(GatedResidualNetwork(self.input_size, self.hidden_size, self.hidden_size, self.dropout))

        self.softmax =  nn.Softmax(dim = -1)


    def forward(self, embedding, context = None):

        if context is not None:
            ## B x T x N
            sparse_weights = self.flattened_grn(embedding, context)
        else:
            sparse_weights = self.flattened_grn(embedding)

        sparse_weights = self.softmax(sparse_weights).unsqueeze(2)
        
        var_outputs = []

        for i in range(self.num_inputs):
            var_outputs.append(self.single_variable_grns[i](embedding[:, :, (i*self.input_size) : (i+1)*self.input_size]))

        var_outputs = torch.stack(var_outputs, axis = -1)
        outputs = var_outputs
        outputs = outputs.sum(axis = -1)
        ## B x T x N

        return outputs, sparse_weights



class TFT(nn.Module):
    def __init__(self, device, batch_size, static_variables, continuous_variables, hidden_size, lstm_layers, dropout, embedding_dim, attn_heads, static_embedding_vocab_sizes, seq_length = 720):
        super(TFT, self).__init__()
        self.device = device
        self.batch_size = batch_size

        self.static_variables = static_variables

        self.continuous_variables = continuous_variables
        
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.dropout = dropout
        self.embedding_dim = embedding_dim
        self.attn_heads = attn_heads
        self.seq_length = seq_length

        self.static_embedding_vocab_sizes = static_embedding_vocab_sizes


        self.static_embedding_layers = nn.ModuleList()
        ## static variable 개수만큼 embedding layer 생성
        for i in range(self.static_variables):
            emb = nn.Embedding(static_embedding_vocab_sizes[i], self.embedding_dim).to(self.device)
            self.static_embedding_layers.append(emb)

        self.time_varying_embedding_layers = nn.ModuleList()

        ## 연속형 변수의 개수만큼 embedding layer 생성
        for i in range(self.continuous_variables):
            emb = nn.Linear(1, self.embedding_dim).to(self.device)
            self.time_varying_embedding_layers.append(emb)

        self.encoder_variable_selection = VariableSelectionNetwork(self.embedding_dim, (self.continuous_variables), self.hidden_size, self.dropout, self.embedding_dim * self.static_variables)

        self.lstm_input_size = self.embedding_dim * (self.continuous_variables + self.static_variables)

        self.lstm_encoder = nn.LSTM(input_size = self.hidden_size, hidden_size = self.hidden_size, num_layers = self.lstm_layers, dropout = self.dropout)

        self.post_lstm_gate = TimeDistributed(GLU(self.hidden_size))
        self.post_lstm_norm = TimeDistributed(nn.BatchNorm1d(self.hidden_size))

        self.static_enrichment = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout, self.embedding_dim * self.static_variables)

        self.position_encoding = PositionalEncoder(self.hidden_size, self.seq_length)

        self.multihead_attn = nn.MultiheadAttention(self.hidden_size, self.attn_heads)

        self.post_attn_gate = TimeDistributed(GLU(self.hidden_size))
        self.post_attn_norm = TimeDistributed(nn.BatchNorm1d(self.hidden_size, self.hidden_size))

        self.pos_wise_ff = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout)

        self.pre_output_norm = TimeDistributed(nn.BatchNorm1d(self.hidden_size, self.hidden_size))
        self.pre_output_gate = TimeDistributed(GLU(self.hidden_size))

        self.output_layer = TimeDistributed(nn.Linear(self.hidden_size, 1), batch_first = True)

    def init_hidden(self, batch_size):
        return torch.zeros(self.lstm_layers, batch_size, self.hidden_size, device = self.device)
    
    def apply_embedding(self, x, static_embedding, apply_masking):
        if apply_masking:
            time_varying_real_vectors = []
            for i in range(self.time_varying_real_variables_decoder):
                emb = self.time_varying_linear_layers[i+self.num_input_series_to_mask](x[:,:,i+self.num_input_series_to_mask].view(x.size(0), -1, 1))
                time_varying_real_vectors.append(emb)
            time_varying_real_embedding = torch.cat(time_varying_real_vectors, dim=2)

        else:
            ## 연속형 범주 변수들에 대한 embedding 및 concat
            time_varying_real_vectors = []
            for i in range(self.continuous_variables):

                emb = self.time_varying_embedding_layers[i](x[:,:,i].view(x.size(0), -1, 1))
                time_varying_real_vectors.append(emb)
            ## B x T x (N x D) 
            time_varying_real_embedding = torch.cat(time_varying_real_vectors, dim=2)
        ## embedding vector 에 static 정보 합치기 위해 확장
        static_embedding = torch.cat(time_varying_real_embedding.size(1)*[static_embedding])
        static_embedding = static_embedding.view(time_varying_real_embedding.size(0),time_varying_real_embedding.size(1),-1)

        embeddings = torch.cat([static_embedding,time_varying_real_embedding], dim=2)
        return embeddings.view(-1,x.size(0),embeddings.size(2)) ## T x B x (N x D)
    
    def encode(self, x, hidden = None):
        batch_size = x.size(1)
        if hidden is None:
            hidden = self.init_hidden(batch_size)

        output, (hidden, cell) = self.lstm_encoder(x, (hidden, hidden))
        # print(f'output: {output.shape}')
        return output, hidden

    def forward(self, x):
        batch_size = x.size(0)
        embedding_vectors = []

        seq_length = x.size(1)
        ## static variable embedding
        for i in range(self.static_variables): 
            emb = self.static_embedding_layers[i](x[:,0,i].long())
            embedding_vectors.append(emb)

        # static embedding : hidden size * 4 
        static_embedding = torch.cat(embedding_vectors, dim= 1)
   
        embeddings_encoder = self.apply_embedding(x.float().to(self.device), static_embedding, apply_masking = False)
        embeddings_encoder, encoder_sparse_weights = self.encoder_variable_selection(embeddings_encoder[:,:,:-(self.embedding_dim*self.static_variables)],embeddings_encoder[:,:,-(self.embedding_dim*self.static_variables):])

        # embedding encoder size : T x B x D
        pe = self.position_encoding(torch.zeros(seq_length, 1, embeddings_encoder.size(2)).to(self.device)).to(self.device)

        embeddings_encoder = embeddings_encoder+pe

        lstm_input = embeddings_encoder
        encoder_output, hidden  = self.encode(embeddings_encoder)
        # lstm output : T x B x D
        lstm_output = encoder_output

        lstm_output = self.post_lstm_gate(lstm_output + lstm_input)

        # static embedding : T x B x D
        static_embedding = torch.cat(lstm_output.size(0)*[static_embedding]).view(lstm_output.size(0), lstm_output.size(1), -1) 
        
        attn_input = self.static_enrichment(lstm_output, static_embedding)
        
        attn_input = self.post_lstm_norm(lstm_output)
        

        seq_len = attn_input.shape[0]  # 시퀀스 길이
        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(self.device)

        attn_output, attn_output_weights = self.multihead_attn(attn_input, attn_input, attn_input, attn_mask = causal_mask)

        ##skip connection over attention
        attn_output = self.post_attn_gate(attn_output) + attn_input
        attn_output = self.post_attn_norm(attn_output)

        output = self.pos_wise_ff(attn_output) #[self.encode_length:,:,:])

        ##skip connection over Decoder
        output = self.pre_output_gate(output) + lstm_output

        #Final output layers
        # output size : B x L x 1
        output = self.pre_output_norm(output)
        emb_vector = output
        output = self.output_layer(output.view(batch_size, -1, self.hidden_size))
        output = output.squeeze(-1)
        return output,encoder_output, attn_output, attn_output_weights, encoder_sparse_weights, emb_vector