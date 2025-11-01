#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
4_explain_shap_word_level.py
修复版：单词级SHAP分析 + 输出Fold+Sentiment+Word+Score总CSV
"""

import os
import shap
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd
import numpy as np
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 使用设备: {DEVICE}")

# 路径配置
OUTPUT_DIR = "../outputs/explanations"
CORRECT_DIR = "../data/processed/correct_predictions"
FINAL_SAVE_PATH = "../outputs/explanations/word_level_shap_total.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 固定参数
MAX_LENGTH = 128
SENTIMENT_MAP = {0: "Negative", 1: "Positive"}  # 按模型类别调整


# ------------------------------------------------------
# 文本转张量（固定维度）
# ------------------------------------------------------
def text_to_tensor(texts, tokenizer):
    if isinstance(texts, str):
        texts = [texts]
    encodings = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )
    input_ids = encodings["input_ids"].cpu().numpy()
    attention_mask = encodings["attention_mask"].cpu().numpy()
    return np.concatenate([input_ids, attention_mask], axis=1), encodings["input_ids"]


# ------------------------------------------------------
# 模型预测包装器
# ------------------------------------------------------
def model_predict(input_array):
    model.eval()
    batch_size = input_array.shape[0]
    input_ids = input_array[:, :MAX_LENGTH].astype(np.int64)
    attention_mask = input_array[:, MAX_LENGTH:].astype(np.int64)
    
    input_ids = torch.tensor(input_ids, dtype=torch.long).to(DEVICE)
    attention_mask = torch.tensor(attention_mask, dtype=torch.long).to(DEVICE)
    
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits, dim=1).cpu().numpy()
        pred_classes = np.argmax(probs, axis=1)
    return probs, pred_classes


# ------------------------------------------------------
# 提取单词级SHAP值（修复数组取整问题）
# ------------------------------------------------------
def extract_word_shap(texts, input_ids_list, shap_values, pred_classes):
    word_shap_list = []
    for text_idx, (text, input_ids, pred_cls) in enumerate(zip(texts, input_ids_list, pred_classes)):
        sentiment = SENTIMENT_MAP.get(pred_cls, f"Class_{pred_cls}")
        
        # 解码token并过滤特殊字符
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        valid_tokens = []
        valid_token_indices = []
        for idx, token in enumerate(tokens):
            if token not in ["[CLS]", "[SEP]", "[PAD]"] and token.strip() != "":
                valid_tokens.append(token)
                valid_token_indices.append(idx)
        
        # 提取当前类别的SHAP值（处理数组情况）
        if isinstance(shap_values, list):
            text_shap = shap_values[pred_cls][text_idx]
        else:
            text_shap = shap_values[text_idx]
        
        # 匹配单词和SHAP值（核心修复：数组转单个值）
        for token_idx, (token, orig_idx) in enumerate(zip(valid_tokens, valid_token_indices)):
            # 合并子词
            if token.startswith("##") and token_idx > 0:
                valid_tokens[token_idx-1] += token.lstrip("##")
                continue
            
            # 关键修复：若SHAP值是数组，取平均值；否则直接用单个值
            shap_val = text_shap[orig_idx]
            if isinstance(shap_val, np.ndarray):
                shap_score = np.mean(shap_val)  # 数组取平均
            else:
                shap_score = shap_val
            # 保留6位小数（用numpy的round函数）
            shap_score_rounded = np.round(shap_score, 6)
            
            word_shap_list.append({
                "Fold": fold,
                "Sentiment": sentiment,
                "Word": token,
                "Score": shap_score_rounded
            })
    return word_shap_list


# ------------------------------------------------------
# 主流程
# ------------------------------------------------------
total_word_shap = []

for fold in range(1, 11):
    model_dir = f"../outputs/models/fold{fold}"
    data_path = f"{CORRECT_DIR}/fold{fold}_correct.csv"

    if not os.path.exists(model_dir) or not os.path.exists(data_path):
        print(f"⚠️ Fold{fold} 模型或数据不存在，跳过")
        continue

    print(f"\n🚀 开始处理 Fold{fold} ...")

    try:
        global model, tokenizer
        model = BertForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
        tokenizer = BertTokenizer.from_pretrained(model_dir)
        model.eval()

        # 加载清洗数据
        df = pd.read_csv(data_path)
        texts = []
        for item in df["Comment"].values:
            if pd.isna(item):
                continue
            text = str(item).strip()
            if text and len(text) > 1:
                texts.append(text)
        if len(texts) > 100:
            texts = texts[:100]
        if len(texts) == 0:
            print(f"⚠️ Fold{fold} 无有效文本，跳过")
            continue
        print(f"📊 有效文本样本数: {len(texts)}")

        # 文本转张量
        X, input_ids_list = text_to_tensor(texts, tokenizer)
        init_X = X[:2]

        # 初始化解释器
        explainer = shap.KernelExplainer(
            model=lambda x: model_predict(x)[0],
            data=init_X,
            link="logit"
        )

        # 计算SHAP值
        print(f"🔍 正在计算 SHAP 值...")
        shap_values = explainer.shap_values(
            X=X,
            nsamples=10,
            batch_size=1,
            silent=True
        )

        # 获取预测类别
        _, pred_classes = model_predict(X)

        # 提取单词级SHAP值
        print(f"📈 正在提取单词级SHAP值...")
        fold_word_shap = extract_word_shap(texts, input_ids_list, shap_values, pred_classes)
        total_word_shap.extend(fold_word_shap)
        print(f"✅ Fold{fold} 完成！提取单词级SHAP值 {len(fold_word_shap)} 条")

    except Exception as e:
        error_msg = str(e)[:150]
        print(f"❌ Fold{fold} 处理失败: {error_msg}")
        continue

# 保存总结果
if total_word_shap:
    df_total = pd.DataFrame(total_word_shap)
    df_total.to_csv(FINAL_SAVE_PATH, index=False, encoding="utf-8-sig")
    print(f"\n🎉 所有 Fold 处理完成！")
    print(f"📁 总结果已保存至: {FINAL_SAVE_PATH}")
    print(f"📊 总数据量：{len(df_total)} 条单词级SHAP记录")
else:
    print(f"\n⚠️ 未生成任何结果，请检查模型和数据是否正常。")