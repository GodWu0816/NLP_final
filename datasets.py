import numpy as np
import random
import torch
from torch.utils.data import Dataset

from common import N_TARGETS


class TextDataset(Dataset):

    def __init__(self, x_features, question_ids, answer_ids, seg_question_ids, 
                 seg_answer_ids, idxs, targets=None):
        self.question_ids = question_ids[idxs].astype(np.int64)
        self.answer_ids = answer_ids[idxs].astype(np.int64)
        self.seg_question_ids = seg_question_ids[idxs].astype(np.int64)
        self.seg_answer_ids = seg_answer_ids[idxs].astype(np.int64)
        self.x_features = x_features[idxs].astype(np.float32)
        if targets is not None: self.targets = targets[idxs].astype(np.float32)
        else: self.targets = np.zeros((self.x_features.shape[0], N_TARGETS), dtype=np.float32)

    def __getitem__(self, idx):
        q_ids = self.question_ids[idx]
        a_ids = self.answer_ids[idx]
        seg_q_ids = self.seg_question_ids[idx]
        seg_a_ids = self.seg_answer_ids[idx]
        x_feats = self.x_features[idx]
        target = self.targets[idx]
        return (x_feats, q_ids, a_ids, seg_q_ids, seg_a_ids), target

    def __len__(self):
        return len(self.x_features)

class LongTextDataset(Dataset):
    def __init__(self, x_features, input_ids, attention_masks, idxs, targets=None):
        """
        x_features: 手動特徵 (numpy array)
        input_ids: 已經包含 Q+A 的 Token IDs (numpy array)
        attention_masks: 對應的 Attention Masks (numpy array)
        idxs: 用來選取特定 Fold 數據的索引 (train_index 或 val_index)
        targets: 預測目標 (y)
        """
        # 使用 idxs 進行切分 (Training/Validation Split)
        self.input_ids = input_ids[idxs]
        self.attention_masks = attention_masks[idxs]
        self.x_features = x_features[idxs].astype(np.float32)
        
        # 處理 targets (測試集可能沒有 targets)
        if targets is not None:
            self.targets = targets[idxs].astype(np.float32)
        else:
            # 預設 30 個 0 (雖然測試集通常用不到這個分支)
            self.targets = np.zeros((self.x_features.shape[0], 30), dtype=np.float32)

    def __getitem__(self, idx):
        # 1. 取得該筆資料的 IDs 和 Mask
        # 轉成 int64 (Long) 是 PyTorch Embedding 層的要求
        input_id = self.input_ids[idx].astype(np.int64)
        mask = self.attention_masks[idx].astype(np.int64)
        
        # 2. 取得手動特徵
        feat = self.x_features[idx]
        
        # 3. 取得目標值
        target = self.targets[idx]
        
        # 回傳格式: (模型輸入參數), 目標值
        # 這裡的順序要跟你 Training Loop 裡的解包順序一致
        return (input_id, mask, feat), target

    def __len__(self):
        return len(self.input_ids)
    
class TransformerOutputDataset(Dataset):

    def __init__(self, x_features, question_outputs, answer_outputs, idxs, 
                 targets=None):
        self.question_outputs = question_outputs[idxs].astype(np.float32)
        self.answer_outputs = answer_outputs[idxs].astype(np.float32)
        self.x_features = x_features[idxs].astype(np.float32)
        if targets is not None: self.targets = targets[idxs].astype(np.float32)
        else: self.targets = np.zeros((self.x_features.shape[0], N_TARGETS), dtype=np.float32)

    def __getitem__(self, idx):
        q_outputs = self.question_outputs[idx]
        a_outputs = self.answer_outputs[idx]
        x_feats = self.x_features[idx]
        target = self.targets[idx]
        return (x_feats, q_outputs, a_outputs), target

    def __len__(self):
        return len(self.x_features)
