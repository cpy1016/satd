#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1_data_preprocess_bt_kfold.py
反译增强 + 十折交叉验证
用于 SATD 情绪分类实验的数据增强与划分。
"""

import os
import re
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from transformers import MarianMTModel, MarianTokenizer
import torch
import warnings

warnings.filterwarnings("ignore")

# ===================== 配置 =====================
RAW_FILE = "../data/labeled_dataset_0.csv"
PROCESSED_DIR = "../data/processed"
CV_DIR = "../data/cv"
AUGMENT_EACH = 1         # 每条生成 1 个增强样本（建议 1～2）
N_SPLITS = 10            # 十折交叉验证
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(CV_DIR, exist_ok=True)

# ===================== Step 1: 加载原始数据 =====================
try:
    df = pd.read_csv(RAW_FILE, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(RAW_FILE, encoding="gbk")

print(f"✅ 原始样本数: {len(df)}")
df = df[['Comment', 'Sentiment']].dropna()
df['Sentiment'] = df['Sentiment'].str.lower().str.strip()
df = df[df['Sentiment'].isin(['negative', 'non-negative'])]
print(f"✅ 过滤后样本数: {len(df)}")
print(df['Sentiment'].value_counts())

# ===================== Step 2: 初始化反译模型 =====================
print("\n📦 加载反译模型（en→de→en），可能需要几分钟 ...")

en2de_model_name = "Helsinki-NLP/opus-mt-en-de"
de2en_model_name = "Helsinki-NLP/opus-mt-de-en"

tokenizer_en2de = MarianTokenizer.from_pretrained(en2de_model_name)
model_en2de = MarianMTModel.from_pretrained(en2de_model_name).to(DEVICE)

tokenizer_de2en = MarianTokenizer.from_pretrained(de2en_model_name)
model_de2en = MarianMTModel.from_pretrained(de2en_model_name).to(DEVICE)

# ===================== Step 3: 定义反译函数 =====================
def back_translate(text: str) -> str:
    """将文本英->德->英反译"""
    if not isinstance(text, str) or len(text.strip()) < 3:
        return text
    try:
        # English → German
        encoded_en = tokenizer_en2de(text, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
        translated_de = model_en2de.generate(**encoded_en)
        de_text = tokenizer_en2de.decode(translated_de[0], skip_special_tokens=True)

        # German → English
        encoded_de = tokenizer_de2en(de_text, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
        translated_en = model_de2en.generate(**encoded_de)
        final_text = tokenizer_de2en.decode(translated_en[0], skip_special_tokens=True)
        return final_text.strip()
    except Exception as e:
        print(f"⚠️ 反译失败: {str(e)[:50]}")
        return text

# ===================== Step 4: 数据增强 =====================
print("\n🚀 执行反译增强 (Back Translation) ...")

augmented_rows = []
for i, row in tqdm(df.iterrows(), total=len(df)):
    for _ in range(AUGMENT_EACH):
        new_comment = back_translate(row['Comment'])
        if new_comment and new_comment.lower() != row['Comment'].lower():
            augmented_rows.append({'Comment': new_comment, 'Sentiment': row['Sentiment']})

aug_df = pd.DataFrame(augmented_rows)
df_aug = pd.concat([df, aug_df], ignore_index=True)
print(f"\n✅ 增强后总样本数: {len(df_aug)}")
print(df_aug['Sentiment'].value_counts())

# 保存增强后完整数据
df_aug.to_csv(os.path.join(PROCESSED_DIR, "labeled_dataset_bt.csv"), index=False)
print(f"✅ 已保存增强数据到 {PROCESSED_DIR}/labeled_dataset_bt.csv")

# ===================== Step 5: 十折交叉验证划分 =====================
print("\n📂 开始十折交叉验证划分 ...")

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

for i, (train_idx, test_idx) in enumerate(skf.split(df_aug['Comment'], df_aug['Sentiment'])):
    fold_dir = os.path.join(CV_DIR, f"fold{i+1}")
    os.makedirs(fold_dir, exist_ok=True)

    train_df = df_aug.iloc[train_idx]
    test_df = df_aug.iloc[test_idx]

    train_df.to_csv(os.path.join(fold_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(fold_dir, "test.csv"), index=False)

    print(f"✅ Fold {i+1}: train={len(train_df)}, test={len(test_df)}")

print("\n🎯 数据处理完成！十折数据已保存到 ../data/cv/fold*/")
print("每折包含 train.csv 与 test.csv，可直接用于 BERT 训练。")
