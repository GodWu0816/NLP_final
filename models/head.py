import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import BertModel

from common import *


class GELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)
    

def lin_layer(n_in, n_out, dropout):
    return nn.Sequential(nn.Linear(n_in, n_out), GELU(), nn.Dropout(dropout))
    

class Head(nn.Module):
    def __init__(self, n_h=256, n_feats=6, n_bert=768, dropout=0.2):
        super().__init__()
        n_x = n_feats + 2 * n_bert
        self.lin = lin_layer(n_in=n_x, n_out=n_h, dropout=dropout)
        self.lin_q = lin_layer(n_in=n_feats + n_bert, n_out=n_h, dropout=dropout)
        self.lin_a = lin_layer(n_in=n_feats + n_bert, n_out=n_h, dropout=dropout)
        self.head_q = nn.Linear(2 * n_h, N_Q_TARGETS)
        self.head_a = nn.Linear(2 * n_h, N_A_TARGETS)
        
    def forward(self, x_feats, x_q_bert, x_a_bert):
        x_q = self.lin_q(torch.cat([x_feats, x_q_bert], dim=1))
        x_a = self.lin_a(torch.cat([x_feats, x_a_bert], dim=1))
        x = self.lin(torch.cat([x_feats, x_q_bert, x_a_bert], dim=1))
        x_q = self.head_q(torch.cat([x, x_q], dim=1))
        x_a = self.head_a(torch.cat([x, x_a], dim=1))
        return torch.cat([x_q, x_a], dim=1)

class CrossFusionHead(nn.Module):
    def __init__(self, hidden_size, n_feats, n_targets=30, dropout=0.2):
        super().__init__()
        # 輸入維度 = BERT向量(768) + 手動特徵(6)
        n_in = hidden_size + n_feats
        
        # 中間層：先融合特徵
        self.fusion_layer = lin_layer(n_in, 512, dropout)
        
        # --- Multi-Sample Dropout 核心 ---
        # 建立 5 個不同的 Dropout 實例 (參數都是 0.3)
        # 這樣每次 forward 時，這 5 個 dropout 會隨機遮掉不同的神經元
        self.dropouts = nn.ModuleList([
            nn.Dropout(dropout) for _ in range(5)
        ])
        # 輸出層：直接預測 30 個目標
        # 這裡不需要像舊的一樣分 head_q 和 head_a，因為 Cross-Encoder 的特徵是混合的
        # 但如果你堅持要分開預測，也可以拆成兩個 Linear
        self.output_layer = nn.Linear(512, n_targets)

    def forward(self, cls_vector, x_feats):
        # 1. 拼接 BERT 向量和手動特徵
        # cls_vector: [Batch, 768]
        # x_feats:    [Batch, 6]
        concat_features = torch.cat([cls_vector, x_feats], dim=1)
        
        # 2. 過融合層
        x = self.fusion_layer(concat_features)
        
        # 3. 輸出分數，使用 Multi-Sample Dropout
        output = torch.mean(torch.stack([
            self.output_layer(dp(x)) for dp in self.dropouts
        ]), dim=0)
        return output