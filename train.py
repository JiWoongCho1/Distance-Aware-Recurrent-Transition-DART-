## 훈련 코드
import os
import warnings
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import torch
from torch.cuda.amp import autocast, GradScaler
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_auc_score, average_precision_score
from loss_func import FocalLoss, AsymmetricLoss, W_BCEWithLogitsLoss
from circ_failure._models.variable_LSTM import MyManyToManyLSTM
from circ_failure._models.IMV_LSTM import IMVTensorLSTM
from circ_failure._models.TFT import TFT
from circ_failure._models.transformer import TransformerEncoderOnly
from circ_failure._utils._utils import visualize_embeddings
from circ_failure._utils._utils import visualize_time_sim_matrix
from circ_failure._utils._utils import visualize_sim_matrix
from circ_failure._utils._utils import visualize_mixed_preds, compute_bin_metrics
from circ_failure._utils._utils import make_matrix
from circ_failure._utils._utils import plot_probability_distributions
from circ_failure._utils._utils import init_collectors, update_collectors_for_batch, finalize_epoch, evaluate_length_signal

from circ_failure._models.LSTM import ManyToManyLSTM, ManyToManySurpriseGRU
from circ_failure._models.LSTM import Vanila_LSTM, Vanila_GRU
import random
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import mean_squared_error

from circ_failure._utils._metrics import cal_auprc
from circ_failure._utils._utils import check_probability
from circ_failure._utils._utils import build_length_stats, interpolate_on_integer_grid, save_len_risk_plot_for_epoch
import optuna
import wandb
import pandas as pd
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
import shap
from circ_failure._models._Informer.model import InformerEncoderOnly
import matplotlib.pyplot as plt
import time
from circ_failure._utils._utils import init_embedding_storage, run_centroid_distance_pipeline, init_shap_window_storage, collect_shap_windows, finalize_shap_window_storage
from circ_failure._utils._utils import _append_block, collect_timestep_embeddings_for_viz, finalize_embedding_storage, run_embedding_visualization_pipeline, plot_shap_importance_paper_style
from circ_failure._models.transformer import EHRLongformerEncoderOnly, PatchTSTEarlyPrediction
parser = argparse.ArgumentParser(description="Train different models")
parser.add_argument("--model", type=str, choices=["mylstm", "imvlstm", "tft", 'lstm', 'transformer', 'longformer'], default= 'mylstm', required=True, help="model to train")
parser.add_argument("--batch_size", type=int, default=64, help="batch size")
parser.add_argument("--label_type", type = str, default = 'hard', choices = ['hard', 'soft'], help = 'label type')
parser.add_argument("--dataset", type=str, choices=["mimic", "hirid"], default= 'hirid', required=True, help="dataset to train")
from pathlib import Path


args = parser.parse_args()

class SHAPOnlyOutput(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)[0]   # tuple의 첫 번째 output만
        if out.dim() == 3:
            out = out.squeeze(-1)
        return out[:, -1].unsqueeze(-1)   # window 마지막 시점 risk
    
class MyDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
    

def collate_fn(batch):
    features, labels = zip(*batch)
    padded_features = pad_sequence([torch.tensor(f) for f in features], batch_first=True, padding_value=-1)
    padded_labels = pad_sequence([torch.tensor(l) for l in labels], batch_first=True, padding_value=-1)
    return padded_features, padded_labels


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False 

def summarize(x):
    if len(x) == 0:
        return {"n": 0, "median": None, "iqr": None, "mean": None}
    x = np.array(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    return {
        "n": int(x.size),
        "median": float(np.median(x)),
        "iqr": float(q3 - q1),
        "mean": float(x.mean()),
    }


def first_alarm_pos(pred, end, thr=0.5):
    """
    pred: 1D np.array, sigmoid probability
    end: onset_pos (exclusive), i.e., only look at pred[:end]
    return: earliest index t < end where pred[t] >= thr, else None
    """
    idx = np.where(pred[:end] >= thr)[0]
    return int(idx[0]) if idx.size > 0 else None


def generate_transition_label(binary_label, decay_rate=0.1):
    """
    binary_label: tensor [T], e.g., [0, 0, 0, 1, 1, 1]
    return: transition label [T], e.g., [0, 0, 1.0, 0.9, 0.8]
    """
    binary_label = binary_label.clone().float()
    idx = (binary_label >= 0.6).nonzero(as_tuple=False)
    if len(idx) == 0:
        return binary_label

    start = idx[0].item()-1
    for i, t in enumerate(range(start, len(binary_label))):
        binary_label[t] = max(0.0, 1.0 - i * decay_rate)

    return binary_label


def train_model(args, train_loader, valid_loader, test_loader, 
               use_amp, scaler, epochs, hidden_size, num_layers, 
               learning_rate, device, loss_func = 'BCE', weight_decay = 0.001, num_heads = 4, ce_weight = 1
                           
        ):

    wandb.init(project = 'Early prediction')
    model_type = args.model
    if args.dataset == 'mimic':
        nput_size = 150
    else:
        nput_size = 174
    output_size = 1

    if loss_func == 'BCE':
        criterion = nn.BCEWithLogitsLoss(reduction= 'mean').to(device)
    elif loss_func == 'Focal':
        criterion = FocalLoss()
    elif loss_func == 'Asymmetric':
        criterion = AsymmetricLoss()
    # elif loss_func == 'W_BCE':
    #     criterion = W_BCEWithLogitsLoss(p, n)
    elif loss_func == 'CE':
        criterion = nn.CrossEntropyLoss(reduction='none')
    ce_weight = ce_weight
    hazard_pos_weight_val: float = 100
    hazard_weight: float = 1.
    hazard_loss_fn = torch.nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor([hazard_pos_weight_val], device=device)
)
    if args.dataset == 'mimic':
        K_PRE = 1
        K_POST = 2
    else:
        K_PRE  = 12   # onset 이전 24 step (예: 2시간)
        K_POST = 24 
    time_weight = 1.0

    print('-'*30 ,'훈련 시작', '-'*30 )        
    print(f'dataset : {args.dataset},  learning_rate: {learning_rate} hidden state : {hidden_size}, num_layers : {num_layers},  weight_decay : {weight_decay}')

    # model = Vanila_LSTM(input_size = nput_size, hidden_size = hidden_size, num_layers = num_layers, output_size = output_size)
    # model = Vanila_GRU(input_size = nput_size, hidden_size = hidden_size, num_layers = num_layers, output_size = output_size)
#     model = EHRLongformerEncoderOnly(
#     input_size=nput_size,
#     hidden_size=hidden_size,
#     output_size=output_size,
#     num_layers=num_layers,
#     num_heads=2,
#     window_size=24,
#     dropout=0.1,
# )
    # model =  ManyToManySurpriseGRU(input_size = nput_size, hidden_size = hidden_size, num_layers = num_layers, output_size = output_size)
    model = ManyToManyLSTM(input_size = nput_size, hidden_size = hidden_size, num_layers = num_layers, output_size = output_size, num_heads = 1)
#     model = TransformerEncoderOnly(
#                     input_dim=nput_size,
#                     embed_dim=hidden_size,        # hidden_size -> embed_dim으로 활용
#                     num_heads=2,                  # heads 수는 원하는 값으로 지정
#                     ff_dim=hidden_size * 2,       # FFN 차원은 일반적으로 4x hidden
#                     num_layers=num_layers,
#                     output_dim=output_size,
#                     dropout=0.1
# )
    # model = InformerEncoderOnly(
    # enc_in=nput_size,   # = D (입력 feature 수)
    # c_out=1,                    # 예: binary classification logit 1개 (회귀면 1 이상)
    # d_model=256,                # EHR면 128~256 많이 씀
    # n_heads=4,                  # d_model % n_heads == 0
    # e_layers=2,                 # 2~3 추천
    # d_ff=512,
    # dropout=0.1,
    # attn="prob",               
    # embed="fixed",             
    # freq="h",                   
    # activation="gelu",
    # output_attention=False,
    # distil=False,              
    # return_seq=True,          
    # ).to(device)
#     model = PatchTSTEarlyPrediction(
#     input_size=nput_size,
#     context_length=8192,
#     patch_length=64,
#     patch_stride=16,
#     d_model=hidden_size,
#     num_hidden_layers=2,
#     num_attention_heads=4,
# ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay = weight_decay)
    model = model.to(device)
    # model = torch.compile(model, mode = 'reduce-overhead', dynamic = True)
    best_auroc = 0
    global_step = 0
    

    for epoch in range(epochs):
        no_mixed_data = 0
        model.train()
        train_loss = 0
        
        pure0_preds = []
        pure1_preds = []
        # break
    
        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            padding_train_lengths = []
            mixed_indices = []
            shock_indices = []
            ce_out_list = []
            ce_lab_list = []
            ce_state_list = []

            train_feature, train_label = batch
            state = train_feature[:, :, -1]        
            state = state.to(device)
            train_feature = train_feature.to(device).float()
            train_label   = train_label.to(device)

            mask = (train_label >= 0)

            padding_train_lengths = mask.sum(dim=1).tolist()  


            optimizer.zero_grad()
            ce_loss_list = []

            if use_amp:
                with autocast():
                    if args.model == 'transformer':
                        padding_mask = (train_label == -1)
                        # output, _= model(train_feature, x_mark_enc = None,src_key_padding_mask = padding_mask)
                        output, emb_vector= model(train_feature, src_mask = None, src_key_padding_mask = padding_mask)
                    elif args.model == 'longformer':
                        output, vector, _ = model(train_feature, mask=mask)
                    else:
                        output, vector, aux= model(train_feature)

                    for i, length in enumerate(padding_train_lengths):
                        y_i = train_label[i, :length].float().view(-1)   # [length]
                        p_i = output[i, :length].view(-1)     
                        state_i = state[i, :length].float().view(-1)

                        ce_out_list.append(p_i)
                        ce_lab_list.append(y_i)
                        ce_state_list.append(state_i)
                    ce_out = torch.cat(ce_out_list, dim=0)
                    ce_lab = torch.cat(ce_lab_list, dim=0)
                    ce_state = torch.cat(ce_state_list, dim=0)

                    # ce_loss_each = criterion(ce_out, ce_lab)
                    # ce_loss_each = ce_loss_each * ce_state
                    ce_loss = criterion(ce_out, ce_lab)
                    # ce_loss = ce_loss_each.sum() / ce_state.sum().clamp(min=1.0)

                    scaler.scale(ce_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

            train_loss += ce_loss.item()
                
        print("ce_weight", ce_weight, "ce_loss", ce_loss.item(), "len trainloader", len(train_loader))
        print(f'train loss : {train_loss}')  
        train_loss /= len(train_loader)
        print(f'Epoch {epoch + 1}, Loss: {train_loss}')

           
        model.eval()
        
        all_valid_preds = []
        all_valid_labels = []
        
        check_padding_valid_lengths = []
        vector_lengths = []
        with torch.no_grad():


            for batch in valid_loader:
                padding_valid_lengths = []
                
                valid_feature, valid_label = batch
                state = valid_feature[:, :, -1].to(device).float()
                valid_feature = valid_feature.to(device).float()
                valid_label = valid_label.to(device)

                mask = (valid_label >= 0)  
                padding_valid_lengths += mask.sum(dim=1).cpu().tolist()
                check_padding_valid_lengths += mask.sum(dim=1).cpu().tolist()
                padding_mask = (valid_label == -1)
            
                with autocast(enabled=True):
                    if args.model == 'lstm':
                        output, vector, _ = model(valid_feature)
                    elif args.model == 'longformer':
                         output, vector, _ = model(valid_feature, mask=mask)
                    elif args.model == 'transformer':
                        # output, vector = model(valid_feature, x_mark_enc = None,src_key_padding_mask = padding_mask)
                        output, _ = model(valid_feature,src_key_padding_mask = padding_mask)
                    else:
                        output, vector, _ = model(valid_feature)
                        

                for i, length in enumerate(padding_valid_lengths):
                    
                    state_seq = state[i, :length]
                    label_seq = valid_label[i][:length]
                    pred_seq = output[i][:length]
                    unique_vals = torch.unique(label_seq)
                    
                    valid_state_mask = (state_seq >= 0.5)
                    # label_seq = label_seq[valid_state_mask]
                    # pred_seq = pred_seq[valid_state_mask]

                    if 0 in unique_vals and 1 in unique_vals:
                        mixed_sigmoid_seq = torch.sigmoid(pred_seq).cpu().numpy()
                        all_valid_preds.append(mixed_sigmoid_seq)
                        all_valid_labels.append(label_seq.cpu().numpy())
                        
                        vector_lengths.append(length)

                    elif 1 in unique_vals:
                        pure1_sigmoid_seq = torch.sigmoid(pred_seq).cpu().numpy()
                        all_valid_preds.append(pure1_sigmoid_seq)
                        all_valid_labels.append(label_seq.cpu().numpy())

                    elif 0 in unique_vals:
                        pure0_sigmoid_seq = torch.sigmoid(pred_seq).cpu().numpy()
                        all_valid_preds.append(pure0_sigmoid_seq)
                        all_valid_labels.append(label_seq.cpu().numpy())
        
        all_valid_preds = np.concatenate(all_valid_preds)
        all_valid_labels = np.concatenate(all_valid_labels)
        y = np.asarray(all_valid_labels).reshape(-1)
        p = np.asarray(all_valid_preds).reshape(-1)
        # y = (y >= 0.5).astype(int)
        print(f'all  valid preds shape : {all_valid_preds.shape}, all valid labels shape : {all_valid_labels.shape}')
        auroc = roc_auc_score(y, p)
        # all_valid_labels = (all_valid_labels >= 0.5).astype(int)
        # auroc = roc_auc_score(all_valid_labels, all_valid_preds)
        print(f'auroc : {auroc}')
   
    print(f"Test 시작")
    model.eval()
    if args.dataset == 'mimic':
        K_PRE, K_POST = 2, 4
        win_len = K_PRE + K_POST + 1
    else:
        K_PRE, K_POST = 24, 48
        win_len = K_PRE + K_POST + 1
    all_preds = []
    all_labels = []
    test_labels = []

    with torch.no_grad():


        mixed_labels = []
        mixed_preds = []
        mixed_vectors = []
        infer_times = []
        for batch in test_loader:
            padding_test_lengths = []
            test_feature, test_label = batch
            state = test_feature[:, :, -1].to(device).float()

            start_time = time.time()
            test_feature = test_feature.to(device).float()
            test_label = test_label.to(device)
            mask = (test_label >= 0)  

            padding_test_lengths += mask.sum(dim=1).cpu().tolist()
            # total_padding_test_lengths += mask.sum(dim=1).cpu().tolist()
            padding_mask = (test_label == -1) # B x L

            with autocast():    
                if model_type == 'mylstm':
                        output, _, _, emb_vector= model(test_feature) 
                elif model_type == 'imvlstm':
                    output, _, _= model(test_feature)
                elif model_type == 'tft':
                    output, _, _, _, _, emb_vector = model(test_feature)
                elif model_type == 'lstm':
                    output, emb_vector, aux = model(test_feature)
                elif model_type == 'transformer':
                    # output, emb_vector = model(test_feature, x_mark_enc = None, src_key_padding_mask = padding_mask)
                    output, emb_vector = model(test_feature,src_key_padding_mask = padding_mask)
                elif model_type == 'longformer':
                    output, emb_vector, _ = model(test_feature, mask=mask)
            output = output.squeeze(-1)

            end_time = time.time()
            batch_infer_time = end_time - start_time
            infer_times.append(batch_infer_time)
            for i, length in enumerate(padding_test_lengths):

                state_seq = state[i, :length]
                eval_mask = (state_seq >= 0.5)

                label_seq = test_label[i][:length]
                pred_seq = output[i][:length]
                # label_seq = label_seq[eval_mask]
                # pred_seq = pred_seq[eval_mask] 

                # emb_seq = emb_vector[i][:length]
                # raw_seq = test_feature[i][:length]

                unique_vals = torch.unique(label_seq)
                test_labels.append(label_seq.cpu().numpy())
                all_preds.append(torch.sigmoid(pred_seq).cpu().numpy())

                y_seq = (label_seq >= 0.5).long().cpu().numpy().reshape(-1)
                p_seq = (torch.sigmoid(pred_seq).cpu().numpy().reshape(-1))

                if np.any(y_seq == 1):
                    mixed_labels.append(y_seq)
                    mixed_preds.append(p_seq)
    
    with torch.no_grad():

        lengths = [len(seq) for seq in test_labels]
        all_preds = np.concatenate(all_preds)
        test_labels = np.concatenate(test_labels)

        mixed_lengths = [len(seq) for seq in mixed_labels]
        all_mixed_labels = np.concatenate(mixed_labels)
        all_mixed_preds = np.concatenate(mixed_preds)

        mask_0 = (all_mixed_labels == 0)
        mask_1 = (all_mixed_labels == 1)
        mean_pred_for_label0 = all_mixed_preds[mask_0].mean()
        mean_pred_for_label1 = all_mixed_preds[mask_1].mean()
        

        test_auroc = roc_auc_score(test_labels, all_preds)
        mixed_auroc = roc_auc_score(all_mixed_labels, all_mixed_preds)
        mixed_ap = average_precision_score(all_mixed_labels, all_mixed_preds)

        # print(f'pure 0 pred mean : {np.mean(np.concatenate(pure0_preds))}, mixed pred 0 mean : {mean_pred_for_label0}, pure 1 pred mean : {mean_pred_for_label1}')
        mixed_auprc, _, _ = cal_auprc(all_mixed_preds, all_mixed_labels, mixed_lengths)
        test_auprc, recalls, precisions = cal_auprc(all_preds, test_labels, lengths)
        
        results = []

        print(f'Test AUPR : {test_auprc}')

        print(f'Test mixed AUPR : {mixed_auprc}')
        # wandb.log({'test auprc' : test_auprc, 'Test mixed auprc' : mixed_auprc, 'Test mixed auroc' : mixed_auroc, 'Test auroc' : test_auroc})

        # visualize_embeddings(all_vectors, all_labels, "lstm_BCE.png")
        # plot_probability_distributions(pure0_preds,  mixed_preds[mask_0],  mixed_preds[mask_1], epoch+1)

    print('End the Training')

    return mixed_auroc, test_auroc, mixed_auprc, test_auprc, mixed_ap, results

if __name__ == '__main__':
    
    # torch.multiprocessing.freeze_support()

    def convert_to_hard_labels(labels, threshold=0.6):
    # labels: list of list of floats
        hard_labels = []
        for seq in labels:
            seq_tensor = torch.tensor(seq)
            seq_tensor = torch.where(seq_tensor >= threshold, torch.tensor(1.0), torch.tensor(0.0))
            hard_labels.append(seq_tensor.tolist())
        return hard_labels
    

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    if args.dataset == 'mimic':
        train_x, labels, padding_train_lengths = torch.load("train_data_mimic_4h.pt")
        valid_x, valid_labels, padding_valid_lengths = torch.load("valid_data_mimic_4h.pt")
        test_x, test_labels, padding_test_lengths = torch.load("test_data_mimic_4h.pt")  
    elif args.dataset == 'hirid':
        train_x, labels, padding_train_lengths = torch.load("train_data_hirid.pt")
        valid_x, valid_labels, padding_valid_lengths = torch.load("valid_data_hirid.pt")
        test_x, test_labels, padding_test_lengths = torch.load("test_data_hirid.pt")

    # 데이터셋 생성
    if args.label_type == 'hard':
        labels = convert_to_hard_labels(labels)
        valid_labels = convert_to_hard_labels(valid_labels)
        test_labels = convert_to_hard_labels(test_labels)

        train_dataset = MyDataset(train_x, labels)
        valid_dataset = MyDataset(valid_x, valid_labels)
        test_dataset = MyDataset(test_x, test_labels)
        
    elif args.label_type == 'soft':
        valid_labels = convert_to_hard_labels(valid_labels)
        test_labels = convert_to_hard_labels(test_labels)

        train_dataset = MyDataset(train_x, labels)
        valid_dataset = MyDataset(valid_x, valid_labels)
        test_dataset = MyDataset(test_x, test_labels)

    # DataLoader 생성
    train_loader = DataLoader(train_dataset, batch_size= 64, shuffle=True,collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)   
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn) 

    use_amp = True
    scaler = GradScaler()

    experiment_configs = [
        {'ce_weight': 1, 'cl_weight': 0., 'temperature': 0.5,'mse_weight': 0.00, 'mono_weight': 0.0,'transition_weight' : 0., 'learning_rate':0.0002}
    ]


    # random_seed = torch.randint(0, 1000, (1,)).item()
    # set_seed(random_seed)
    cld_weight = 0
    cl_stay_weight = 0
    cl_time_weight = 0
    auprc_list = []
    mixed_auprc_list = []
    auroc_list = []
    mixed_auroc_list = []
    mixed_ap_list = []
    all_bucket_results = []

    for i in [2024, 2025, 2026]:
        scaler = GradScaler()

        set_seed(i)
        mixed_auroc, auroc, mixed_auprc, auprc, mixed_ap, results = train_model(
            args, train_loader, valid_loader, test_loader,
            use_amp=use_amp,
            scaler=scaler,
            epochs=3,                      # ✅ 네 요청대로 30
            hidden_size=32,
            num_layers=1,
            learning_rate=0.002,
            device=device,
            loss_func='BCE',
            num_heads = 1,
            ce_weight = 1
        )
       
        mixed_auprc_list.append(mixed_auprc)
        auprc_list.append(auprc)
        mixed_auroc_list.append(mixed_auroc)
        auroc_list.append(auroc)
        mixed_ap_list.append(mixed_ap)

        all_bucket_results.extend(results)

    print(f'Final mixed AUROC mean : {np.mean(mixed_auroc_list)}')
    print(f'Final AUROC mean : {np.mean(auroc_list)}')
    print(f'Final mixed AUPRC mean : {np.mean(mixed_auprc_list)}')
    print(f'Final AUPRC mean : {np.mean(auprc_list)}')
    print(f'Final mixed AP mean : {np.mean(mixed_ap_list)}')

    ## std:
    print(f'Final mixed AUROC std : {np.std(mixed_auroc_list, ddof=1)}')
    print(f'Final AUROC std : {np.std(auroc_list, ddof=1)}')
    print(f'Final mixed AUPRC std : {np.std(mixed_auprc_list, ddof=1)}')
    print(f'Final AUPRC std : {np.std(auprc_list, ddof=1)}')
    print(f'Final mixed AP std : {np.std(mixed_ap_list, ddof=1)}')


