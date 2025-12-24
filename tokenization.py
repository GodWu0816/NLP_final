import numpy as np
from tqdm import tqdm

from transformers import BertTokenizer, RobertaTokenizer, AlbertTokenizer, XLNetTokenizer
from transformers import AutoTokenizer

tokenizers = {
    'bert-base-uncased': BertTokenizer,
    'roberta-base': RobertaTokenizer,
    'xlnet-base-cased': XLNetTokenizer,
    'albert-base-v2': AlbertTokenizer
}


def tokenize(df, pretrained_model_str='bert-base-uncased'):
    print(f'Tokenize inputs for model {pretrained_model_str}...')

    tokenizer = tokenizers[pretrained_model_str].from_pretrained(pretrained_model_str)
    seg_ids_all, ids_all = {}, {}
    max_seq_len = 512
    
    for text, cols in [('question', ['question_title', 'question_body']), 
                       ('answer', ['question_title', 'answer'])]:
        ids, seg_ids = [], []
        for x1, x2 in tqdm(df[cols].values):
            encoded_inputs = tokenizer.encode_plus(
                x1, x2, add_special_tokens=True, max_length=max_seq_len, 
                pad_to_max_length=True, return_token_type_ids=True
            )
            ids.append(encoded_inputs['input_ids'])
            seg_ids.append(encoded_inputs['token_type_ids'])
        
        ids_all[text] = np.array(ids)
        seg_ids_all[text] = np.array(seg_ids)
    
    return ids_all, seg_ids_all

def tokenize_modernbert(df, pretrained_model_str='answerdotai/ModernBERT-base'):
    print(f'Tokenize inputs for model {pretrained_model_str}...')

    # 1. 自動載入對應的 Tokenizer (支援 Fast Tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_str)
    
    # 2. 設定長度 (建議 1024 或 2048，視顯卡記憶體而定)
    # ModernBERT 支援到 8192，但 QUEST 資料通常不需要那麼長
    max_seq_len = 1024 
    
    ids = []
    attention_masks = [] # ModernBERT 用 attention_mask 比 seg_ids 重要
    
    # 3. 準備資料
    # Cross-Encoder 的邏輯是：把 Question 和 Answer 視為一對
    # 這裡我們把 Title + Body 當作第一句，Answer 當作第二句
    
    # 為了避免 pandas 取值錯誤，建議轉成 list 處理
    q_titles = df['question_title'].values.tolist()
    q_bodies = df['question_body'].values.tolist()
    answers = df['answer'].values.tolist()
    
    # 組合 Question 字串 (標題 + 空白 + 內文)
    questions_full = [t + " " + b for t, b in zip(q_titles, q_bodies)]
    
    print("Encoding...")
    
    # 4. 批量編碼 (Batch Encoding) - 比迴圈快很多
    # tokenizer 可以直接接受兩個列表，它會自動幫你加上 [SEP]
    # 格式會變成: [CLS] Question... [SEP] Answer... [SEP]
    encoded_inputs = tokenizer(
        questions_full,      # 第一句 (Q)
        answers,             # 第二句 (A)
        add_special_tokens=True,
        max_length=max_seq_len,
        padding='max_length', # 取代舊的 pad_to_max_length
        truncation=True,      # 務必加上截斷，不然會報錯
        return_tensors='np',  # 直接回傳 numpy array
        return_token_type_ids=False # ModernBERT 不需要 seg_ids
    )
    
    ids = encoded_inputs['input_ids']
    attention_masks = encoded_inputs['attention_mask']
    
    # 回傳 input_ids 和 attention_mask
    return ids, attention_masks
