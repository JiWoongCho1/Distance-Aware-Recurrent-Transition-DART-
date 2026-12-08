import torch
import torch.nn as nn


class IMVTensorLSTM(nn.Module):
    def __init__(self, input_dim , output_dim, n_units, init_std = 0.02):
        super(IMVTensorLSTM, self).__init__()

        self.U_j = nn.Parameter(torch.randn(input_dim, 1, n_units)*init_std)
        self.U_i = nn.Parameter(torch.randn(input_dim, 1, n_units)*init_std)
        self.U_f = nn.Parameter(torch.randn(input_dim, 1, n_units)*init_std)
        self.U_o = nn.Parameter(torch.randn(input_dim, 1, n_units)*init_std)

        self.W_j = nn.Parameter(torch.randn(input_dim, n_units, n_units)*init_std)
        self.W_i = nn.Parameter(torch.randn(input_dim, n_units, n_units)*init_std)
        self.W_f = nn.Parameter(torch.randn(input_dim, n_units, n_units)*init_std)
        self.W_o = nn.Parameter(torch.randn(input_dim, n_units, n_units)*init_std)

        self.b_j = nn.Parameter(torch.randn(input_dim, n_units)*init_std)
        self.b_i = nn.Parameter(torch.randn(input_dim, n_units)*init_std)
        self.b_f = nn.Parameter(torch.randn(input_dim, n_units)*init_std)
        self.b_o = nn.Parameter(torch.randn(input_dim, n_units)*init_std)

        self.F_alpha_n = nn.Parameter(torch.randn(input_dim, n_units, 1)*init_std)
        self.F_alpha_n_b = nn.Parameter(torch.randn(input_dim, 1)*init_std)

        self.F_beta = nn.Linear(2*n_units, 1)
        self.Phi = nn.Linear(2*n_units, output_dim)
        self.n_units = n_units
        self.input_dim = input_dim

    
    def forward(self, x):
        """
        x : [B x T x N]

        """
        B, T, N = x.shape
        D = self.n_units

        outputs_stacked = torch.zeros(B, T, N, D, T).cuda()
        h_tilda_t_stacked = torch.zeros(B, T, N, D).cuda()
        h_tilda_t_memory = []
        alpha_list = []
        beta_list = []
        mean_list = []
        emv_vector_list = []
        
        h_tilda_t = torch.zeros(x.shape[0], self.input_dim, self.n_units).cuda() # B x N x D
        c_tilda_t = torch.zeros(x.shape[0], self.input_dim, self.n_units).cuda() # B x N x D

        for t in range(x.shape[1]):  
            # j tilda t : B x N x D -> B x N x D
            j_tilda_t = torch.tanh(torch.einsum('bij, ijk -> bik', h_tilda_t, self.W_j) + \
                                   torch.einsum('bij, jik -> bjk', x[:, t, :].unsqueeze(1), self.U_j) + self.b_j)
            # input, forget, output gate: B x N x D 
            i_tilda_t = torch.sigmoid(torch.einsum('bij, ijk -> bik', h_tilda_t, self.W_i) + \
                                      torch.einsum('bij, jik -> bjk', x[:, t, :].unsqueeze(1), self.U_i) + self.b_i)
            
            f_tilda_t = torch.sigmoid(torch.einsum("bij,ijk->bik", h_tilda_t, self.W_f) + \
                                torch.einsum("bij,jik->bjk", x[:,t,:].unsqueeze(1), self.U_f) + self.b_f)
            
            o_tilda_t = torch.sigmoid(torch.einsum("bij,ijk->bik", h_tilda_t, self.W_o) + \
                                torch.einsum("bij,jik->bjk", x[:,t,:].unsqueeze(1), self.U_o) + self.b_o)
            
            # c tilda t : B x N x D
            c_tilda_t = f_tilda_t * c_tilda_t + i_tilda_t * j_tilda_t

            # h tilda t : B x N x D
            h_tilda_t = o_tilda_t * torch.tanh(c_tilda_t)
            h_tilda_t_memory.append(h_tilda_t)
            # h tilda t stacked : B x T x N x D
            h_tilda_t_stacked[:, :t+1, :, :] = torch.stack(h_tilda_t_memory, dim=1) 

            ## B x t x N x D 
            output = h_tilda_t_stacked[:, :t+1, :, :]
            
            # alphas : B x t x N x 1
            alphas = torch.tanh(torch.einsum('btij, ijk -> btik', output, self.F_alpha_n) + self.F_alpha_n_b) ## tanh 는 코드 작성자가 임의로 넣은 듯

            # alphas :B x T x N x 1 ,,,  temporal attention
            alphas = torch.exp(alphas) 
            denominator = torch.sum(alphas, dim=1, keepdim=True)
            alphas = alphas / denominator ## B x t x N x 1
            # alphas = alphas.detach()
            # g n : B x N x D
            
  
            weighted_output = alphas * output
            if torch.isnan(weighted_output).any() or torch.isinf(weighted_output).any():
                print("weighted_output has nan")
            g_n = torch.sum(weighted_output.detach(), dim = 1) 


            # hg : B x N x 2D
            hg = torch.cat([g_n, h_tilda_t], dim=2) 
            ## mu : B x N x 1
            mu = self.Phi(hg)           
            ## B x N x 1   ,,, variable attention
            betas = torch.tanh(self.F_beta(hg))  
            betas = torch.exp(betas) 
            # print(f'betas shape : {betas.shape}')
            betas = betas / torch.sum(betas, dim=1, keepdim=True)

            emv_vector = betas * mu
            mean = torch.sum(emv_vector, dim=1)  
            
            # alpha_list.append(alphas)
            beta_list.append(betas)
            mean_list.append(mean)
            # print(f' emv _ vector : {emv_vector[:, t].shape}')
            emv_vector_list.append(emv_vector)

            if t+1 == x.shape[1]:
                mean_list_memory = torch.stack(mean_list, dim=1)
                # alpha_list_memory = torch.cat(alpha_list, dim=1)
                ## alpha 는 variable temporal attention 을 가지고 있으므로 일단 제외
                beta_list_memory = torch.stack(beta_list, dim=1)
                emv_vector_list = torch.stack(emv_vector_list, dim=1)
                # print(f'emv _vector_list shape : {emv_vector_list.shape}')
        mean_list_memory = mean_list_memory.squeeze(-1)
        beta_list_memory = beta_list_memory.squeeze(-1)
        emv_vector_list = emv_vector_list.squeeze(-1)

        return mean_list_memory, beta_list_memory, emv_vector_list
