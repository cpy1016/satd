#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2_train_bert_cv.py
十折交叉验证 BERT 训练，用于 SATD 情绪分类任务
保存每折模型与正确分类样本。
"""

import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from tqdm import tqdm
import torch.nn.functional as F
import warnings

warnings.filterwarnings("ignore")

# ======= 配置 =======
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3          # 可根据 GPU 能力调整
LR = 5e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = "../data/cv"
OUTPUT_DIR = "../outputs/models"
CORRECT_DIR = "../data/processed/correct_predictions"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CORRECT_DIR, exist_ok=True)

# ======= 数据集类 =======
class SATDDataset(Dataset):
    def __init__(self, encodings, labels, texts):
        self.encodings = encodings
        self.labels = labels
        self.texts = texts
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        item['text'] = self.texts[idx]
        return item

# ======= 主训练循环 =======
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

for fold in range(1, 11):
    print(f"\n===================== Fold {fold}/10 =====================")
    train_path = f"{DATA_DIR}/fold{fold}/train.csv"
    test_path = f"{DATA_DIR}/fold{fold}/test.csv"
    if not os.path.exists(train_path):
        print(f"⚠️ 找不到 Fold {fold} 数据，跳过")
        continue

    # 加载数据
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    label_map = {'negative': 0, 'non-negative': 1}
    train_labels = [label_map[l] for l in train_df['Sentiment']]
    test_labels = [label_map[l] for l in test_df['Sentiment']]

    # 编码
    train_enc = tokenizer(train_df['Comment'].tolist(), truncation=True, padding=True, max_length=MAX_LENGTH)
    test_enc = tokenizer(test_df['Comment'].tolist(), truncation=True, padding=True, max_length=MAX_LENGTH)

    train_dataset = SATDDataset(train_enc, train_labels, train_df['Comment'].tolist())
    test_dataset = SATDDataset(test_enc, test_labels, test_df['Comment'].tolist())
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # 模型
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # ===== 训练 =====
    for epoch in range(EPOCHS):
        model.train()
        loop = tqdm(train_loader, total=len(train_loader))
        total_loss = 0
        for batch in loop:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            loop.set_description(f"Fold {fold} | Epoch {epoch+1}/{EPOCHS} | Loss {loss.item():.4f}")
        print(f"Epoch {epoch+1} 平均损失: {total_loss/len(train_loader):.4f}")

    # ===== 测试 =====
    model.eval()
    correct_texts, correct_labels = [], []
    correct, total = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            texts = batch['text']
            logits = model(input_ids, attention_mask=attention_mask).logits
            preds = torch.argmax(F.softmax(logits, dim=1), dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            for p, l, t in zip(preds, labels, texts):
                if p == l:
                    correct_texts.append(t)
                    correct_labels.append('negative' if l.item() == 0 else 'non-negative')

    acc = correct / total
    print(f"✅ Fold {fold} 准确率: {acc:.4f}")

    # 保存模型与结果
    fold_dir = os.path.join(OUTPUT_DIR, f"fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)
    model.save_pretrained(fold_dir)
    tokenizer.save_pretrained(fold_dir)

    correct_df = pd.DataFrame({'Comment': correct_texts, 'Sentiment': correct_labels})
    correct_path = os.path.join(CORRECT_DIR, f"fold{fold}_correct.csv")
    correct_df.to_csv(correct_path, index=False)
    print(f"✅ Fold {fold} 正确样本已保存到: {correct_path}")

print("\n🎯 十折训练完成，模型与正确样本已全部保存。")
