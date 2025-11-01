#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5_explain_breakdown_cv.py
十折 Breakdown 可解释
"""

import os, re
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd
from tqdm import tqdm
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "../outputs/explanations"
CORRECT_DIR = "../data/processed/correct_predictions"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def predict_proba(model, tokenizer, texts):
    enc = tokenizer(texts, truncation=True, padding=True, return_tensors="pt", max_length=128).to(DEVICE)
    with torch.no_grad():
        logits = model(**enc).logits
        probs = F.softmax(logits, dim=1).cpu().numpy()
    return probs

def breakdown_explain(model, tokenizer, text, target_class):
    base_score = predict_proba(model, tokenizer, [text])[0][target_class]
    words = re.findall(r'\b[a-zA-Z]{2,}\b', text)
    contrib = {}
    for w in words:
        masked = re.sub(r'\b' + re.escape(w) + r'\b', '[MASK]', text)
        new_score = predict_proba(model, tokenizer, [masked])[0][target_class]
        contrib[w] = base_score - new_score
    return contrib

all_results = []
for fold in range(1, 11):
    model_dir = f"../outputs/models/fold{fold}"
    data_path = f"{CORRECT_DIR}/fold{fold}_correct.csv"
    if not os.path.exists(data_path): continue

    model = BertForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    df = pd.read_csv(data_path)

    for sentiment in ['negative', 'non-negative']:
        subset = df[df['Sentiment'] == sentiment]
        target = 1 if sentiment == 'negative' else 0
        for text in tqdm(subset['Comment'].tolist(), desc=f"BreakDown Fold{fold} {sentiment}"):
            contrib = breakdown_explain(model, tokenizer, text, target)
            for w, s in sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)[:10]:
                all_results.append({
                    'Fold': fold,
                    'Sentiment': sentiment,
                    'Word': w,
                    'Score': -s if sentiment == 'negative' else s
                })

break_df = pd.DataFrame(all_results)
break_df.to_csv(os.path.join(OUTPUT_DIR, "breakdown_explanations.csv"), index=False)
print(f"\n✅ Breakdown 解释结果保存到 {OUTPUT_DIR}/breakdown_explanations.csv")
