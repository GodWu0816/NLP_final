import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import BertModel, XLNetModel, RobertaModel

from models.head import Head, CrossFusionHead
from common import *
from transformers import AutoModel, AutoConfig
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# 3. 定義 ModernBERT Cross-Encoder 主模型
class ModernBertCrossEncoder(nn.Module):
    def __init__(self, model_name='answerdotai/ModernBERT-base', n_feats=5, num_labels=30, internal_dropout=0.15,  embedding_dropout=0.10,  head_dropout=0.30):
        super().__init__()
        # ✅ 先拿 ModernBERT 的 config，再改「它真的用到」的 dropout 欄位
        config = AutoConfig.from_pretrained(model_name)
        config.attention_dropout = internal_dropout   # 注意力 dropout
        config.mlp_dropout = internal_dropout         # FFN/MLP dropout
        config.embedding_dropout = embedding_dropout  # embedding dropout
        # 載入 ModernBERT
        # 注意：Cross-Encoder 不需要 resize_type_embeddings，也不需要 Pooling 層
        self.bert = AutoModel.from_pretrained(model_name,
                                              config=config) # 增加注意力機制 dropout
        self.config = self.bert.config
        
        # 使用新的 Head
        self.head = CrossFusionHead(
            hidden_size=self.config.hidden_size, # 通常是 768
            n_feats=n_feats,
            n_targets=num_labels,
            dropout=head_dropout
        )

    def forward(self, input_ids, attention_mask, x_feats):
        """
        input_ids: 已經包含 [CLS] Q [SEP] A [SEP] 的序列
        x_feats: 手動特徵 (qt_wc, qb_wc 等等)
        """
        # 1. 通過 ModernBERT
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # 2. 取出 [CLS] Token (第一個 token)
        # 這是 Cross-Encoder 的標準做法，代表整句語意
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # 3. 丟進 Head 進行特徵融合與預測
        logits = self.head(cls_output, x_feats)
        
        return logits
    
import torch

class FGM:
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def _get_embed_weight(self):
        # 你的 wrapper 可能有 self.bert
        base = getattr(self.model, "bert", self.model)
        return base.get_input_embeddings().weight  # ModernBERT: embeddings.tok_embeddings.weight :contentReference[oaicite:2]{index=2}

    def attack(self, epsilon=1.0):
        emb = self._get_embed_weight()
        if emb.grad is None:
            return

        self.backup["emb"] = emb.data.clone()
        grad = emb.grad
        norm = torch.norm(grad)
        if norm != 0 and not torch.isnan(norm):
            r_at = epsilon * grad / (norm + 1e-12)
            with torch.no_grad():
                emb.add_(r_at)

    def restore(self):
        emb = self._get_embed_weight()
        if "emb" in self.backup:
            with torch.no_grad():
                emb.copy_(self.backup["emb"])
        self.backup = {}
