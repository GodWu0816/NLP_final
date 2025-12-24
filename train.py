import os
import time
import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW

from common import TARGETS, N_TARGETS
from utils.helpers import init_logger, init_seed
from datasets import TextDataset, LongTextDataset
from tokenization import tokenize, tokenize_modernbert
from learning import Learner
from one_cycle import OneCycleLR
from create_features import get_ohe_categorical_features
from evaluation import spearmanr_torch, get_cvs
from inference import infer

from models.siamese_transformers import SiameseBert, SiameseRoberta, SiameseXLNet
from models.double_transformers import DoubleAlbert
from models.modern_bert import ModernBertCrossEncoder


models = {
    'siamese_bert': SiameseBert,
    'siamese_roberta': SiameseRoberta,
    'siamese_xlnet': SiameseXLNet,
    'double_albert': DoubleAlbert,
    'modern_bert': ModernBertCrossEncoder
}


pretrained_models = {
    'siamese_bert': 'bert-base-uncased',
    'siamese_roberta': 'roberta-base',
    'siamese_xlnet': 'xlnet-base-cased',
    'double_albert': 'albert-base-v2',
    'modern_bert': 'answerdotai/ModernBERT-base'
}


def get_optimizer_param_groups(model, lr, weight_decay):
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], 
         'weight_decay': weight_decay, 'lr': lr},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 
         'weight_decay': 0.0, 'lr': lr}
    ]
    return optimizer_grouped_parameters


def get_optimizer(model, lr, weight_decay, model_type='siamese'):
    param_groups = get_optimizer_param_groups(model.head, lr, weight_decay)
    if model_type == 'siamese':
        param_groups += get_optimizer_param_groups(model.transformer, lr / 100, weight_decay)
    elif model_type == 'double':
        param_groups += get_optimizer_param_groups(model.q_transformer, lr / 100, weight_decay)
        param_groups += get_optimizer_param_groups(model.a_transformer, lr / 100, weight_decay)
    else: # modern_bert
        param_groups += get_optimizer_param_groups(model.bert, lr / 100, weight_decay)
    return AdamW(param_groups)


def build_parser():
    parser = argparse.ArgumentParser(description='Perform first stage of training.')
    parser.add_argument('-model_name', type=str, default='siamese_roberta')
    parser.add_argument('-checkpoint_dir', type=str, default='checkpoints/QA/')
    parser.add_argument('-log_dir', type=str, default='logs/')
    parser.add_argument('-data_dir', type=str, default='data/')
    return parser


if __name__=='__main__':

    parser = build_parser()
    args = parser.parse_args()

    model_name = args.model_name
    model_type = 'double' if model_name == 'double_albert' else 'siamese'
    if model_name == 'modern_bert':
        model_type = 'modern_bert'
    checkpoint_dir = args.checkpoint_dir
    log_dir = args.log_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    main_logger = init_logger(log_dir, f'train_main_{model_name}.log')


    # Import data
    test  = pd.read_csv(f'{args.data_dir}test.csv')
    train = pd.read_csv(f'{args.data_dir}train.csv')

    # Min Max scale target after rank transformation
    for col in TARGETS:
        train[col] = train[col].rank(method="average")
    train[TARGETS] = MinMaxScaler().fit_transform(train[TARGETS])
    y = train[TARGETS].values

    # Get model inputs
    if model_name == 'modern_bert':
        ids_train, attention_masks_train = tokenize_modernbert(
            train, pretrained_model_str=pretrained_models[model_name])
    else:
        ids_train, seg_ids_train = tokenize(train, pretrained_model_str=pretrained_models[model_name])
        
    cat_features_train, _ = get_ohe_categorical_features(train, test, 'category')


    # Set training parameters
    device       = 'cuda'
    num_workers  = 10
    n_folds      = 5
    lr           = 0.001
    n_epochs     = 10
    bs           = 16
    grad_accum   = 2
    weight_decay = 0.02
    loss_fn      = nn.BCEWithLogitsLoss()

    # Start training
    init_seed()
    folds = GroupKFold(n_splits=n_folds).split(
        X=train['question_body'], groups=train['question_body'])
    oofs = np.zeros((len(train), N_TARGETS))

    main_logger.info(f'Start training model {model_name}...')

    for fold_id, (train_index, valid_index) in enumerate(folds):
        
        main_logger.info(f'Fold {fold_id + 1} started at {time.ctime()}')
        
        fold_logger = init_logger(log_dir, f'train_fold_{fold_id+1}_{model_name}.log')
        if model_name == 'modern_bert':
            train_loader = DataLoader(
                LongTextDataset(
                    x_features=cat_features_train,
                    input_ids=ids_train,         # 這裡直接傳入 Cross-Encoder 的 IDs
                    attention_masks=attention_masks_train, # 這裡傳入 masks
                    idxs=train_index,            # 切分索引
                    targets=y                    # 目標值
                ),
                batch_size=bs,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True # 如果有顯卡，加上這個通常會快一點點
            )

            # 驗證集 Loader (類似邏輯)
            valid_loader = DataLoader(
                LongTextDataset(
                    x_features=cat_features_train,
                    input_ids=ids_train,
                    attention_masks=attention_masks_train,
                    idxs=valid_index, # 注意這裡是 val_index
                    targets=y
                ),
                batch_size=bs,
                shuffle=False, # 驗證集不需要 shuffle
                num_workers=num_workers
            )
        else: 
            
            train_loader = DataLoader(
                TextDataset(cat_features_train, ids_train['question'], ids_train['answer'],
                            seg_ids_train['question'], seg_ids_train['answer'], train_index, y), 
                batch_size=bs, shuffle=True, num_workers=num_workers
            )
            valid_loader = DataLoader(
                TextDataset(cat_features_train, ids_train['question'], ids_train['answer'],
                            seg_ids_train['question'], seg_ids_train['answer'], valid_index, y), 
                batch_size=bs, shuffle=False, num_workers=num_workers
            )
        
        model = models[model_name]()
        
        optimizer = get_optimizer(model, lr, weight_decay, model_type)
        scheduler = OneCycleLR(optimizer, n_epochs=n_epochs, n_batches=len(train_loader))

        learner = Learner(
            model, 
            optimizer, 
            train_loader, 
            valid_loader, 
            loss_fn, 
            device, 
            n_epochs, 
            f'{model_name}_fold_{fold_id + 1}', 
            checkpoint_dir, 
            scheduler, 
            metric_spec={'spearmanr': spearmanr_torch}, 
            monitor_metric=True,
            minimize_score=False, 
            logger=fold_logger,
            grad_accum=grad_accum,
            batch_step_scheduler=True,
            long = True if model_name == 'modern_bert' else False
        )
        learner.train()
            
        oofs[valid_index] = infer(
            learner.model, valid_loader, learner.best_checkpoint_file, device)
        
    main_logger.info(f'Finished training {model_name}')


    # Print CV scores
    ix = np.where(train.groupby("question_body")["host"].transform("count")==1)[0] # unique question index
    main_logger.info('CVs:')
    main_logger.info(get_cvs(oofs, y, ix))

    # Store OOFs
    os.makedirs('oofs/', exist_ok=True)
    pd.DataFrame(oofs, columns=TARGETS).to_csv(f'oofs/{model_name}_oofs.csv')
