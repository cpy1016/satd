#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3_explain_lime_cv.py
对十折正确预测样本使用 LIME 生成解释
"""

import os
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
from lime.lime_text import LimeTextExplainer
import pandas as pd
from tqdm import tqdm
import re
import numpy as np
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english')) | {'todo', 'fixme', 'xxx'}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "../outputs/explanations"
CORRECT_DIR = "../data/processed/correct_predictions"
os.makedirs(OUTPUT_DIR, exist_ok=True)

explainer = LimeTextExplainer(class_names=['non-negative', 'negative'])
all_results = []

def predict_proba(model, tokenizer, texts):
    enc = tokenizer(texts, truncation=True, padding=True, return_tensors="pt", max_length=128).to(DEVICE)
    with torch.no_grad():
        logits = model(**enc).logits
        probs = F.softmax(logits, dim=1).cpu().numpy()
    return probs

for fold in range(1, 11):
    model_dir = f"../outputs/models/fold{fold}"
    data_path = f"{CORRECT_DIR}/fold{fold}_correct.csv"
    if not os.path.exists(data_path): continue

    model = BertForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    df = pd.read_csv(data_path)

    for sentiment in ['negative', 'non-negative']:
        subset = df[df['Sentiment'] == sentiment]
        for text in tqdm(subset['Comment'].tolist(), desc=f"LIME Fold{fold} {sentiment}"):
            if len(str(text)) < 3: continue
            try:
                exp = explainer.explain_instance(text, lambda x: predict_proba(model, tokenizer, x),
                                                 num_features=10, num_samples=1000)
                for word, weight in exp.as_list():
                    all_results.append({
                        'Fold': fold,
                        'Sentiment': sentiment,
                        'Word': word,
                        'Score': -weight if sentiment == 'negative' else weight
                    })
            except Exception as e:
                print(f"⚠️ LIME失败: {str(e)[:50]}")

lime_df = pd.DataFrame(all_results)
lime_df.to_csv(os.path.join(OUTPUT_DIR, "lime_explanations.csv"), index=False)
print(f"\n✅ LIME 解释结果保存到 {OUTPUT_DIR}/lime_explanations.csv")
