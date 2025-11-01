#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
6_rq1_analysis_cv.py
跨十折的 RQ1 分析：
统计 LIME / SHAP / BreakDown 各方法在正负情绪下的重要词汇分布，
并计算平均显著性检验结果。
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.stats import ttest_ind, wilcoxon
import os
from collections import defaultdict

# ============= 配置 =============
EXPLAIN_DIR = "../outputs/explanations"
PLOT_DIR = "../outputs/plots"
os.makedirs(PLOT_DIR, exist_ok=True)
TOP_K = 10

# ============= 加载解释文件 =============
def load_df(file, name):
    path = os.path.join(EXPLAIN_DIR, file)
    if not os.path.exists(path):
        print(f"⚠️ 找不到 {file}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df['Method'] = name
    return df

lime_df = load_df("lime_explanations.csv", "LIME")
shap_df = load_df("shap_explanations.csv", "SHAP")
break_df = load_df("breakdown_explanations.csv", "BreakDown")
all_df = pd.concat([lime_df, shap_df, break_df], ignore_index=True)
all_df = all_df.dropna(subset=['Word', 'Score', 'Sentiment'])

# ============= 汇总统计 =============
def get_top_words(df, sentiment, top_k=10):
    sub = df[df['Sentiment'] == sentiment]
    if sentiment == 'negative':
        sub = sub[sub['Score'] < 0]
    else:
        sub = sub[sub['Score'] > 0]
    if sub.empty:
        return pd.DataFrame(columns=['Word', 'Frequency', 'Avg_Score'])
    res = (sub.groupby('Word')['Score']
           .agg(['count', 'mean'])
           .reset_index()
           .sort_values('mean', key=lambda x: abs(x), ascending=False)
           .head(top_k))
    res.rename(columns={'count': 'Frequency', 'mean': 'Avg_Score'}, inplace=True)
    return res

methods = {"LIME": lime_df, "SHAP": shap_df, "BreakDown": break_df}
results = defaultdict(dict)

for sentiment in ['negative', 'non-negative']:
    print(f"\n=== Sentiment: {sentiment} ===")
    for name, df in methods.items():
        top_words = get_top_words(df, sentiment, TOP_K)
        results[sentiment][name] = top_words
        print(f"\n{name} Top-{TOP_K} Words ({sentiment}):")
        print(top_words[['Word', 'Frequency', 'Avg_Score']])

# ============= 显著性检验 =============
def sig_test(df1, df2, sentiment):
    s1 = df1[df1['Sentiment'] == sentiment]['Score']
    s2 = df2[df2['Sentiment'] == sentiment]['Score']
    if len(s1) < 2 or len(s2) < 2:
        return None
    t_stat, t_p = ttest_ind(s1, s2, equal_var=False)
    m = min(len(s1), len(s2))
    w_stat, w_p = wilcoxon(s1[:m], s2[:m])
    return {'t_p': t_p, 'w_p': w_p}

pairs = [('LIME', 'SHAP'), ('LIME', 'BreakDown'), ('SHAP', 'BreakDown')]
sig_results = {}

for sentiment in ['negative', 'non-negative']:
    for m1, m2 in pairs:
        test = sig_test(methods[m1], methods[m2], sentiment)
        if test:
            sig_results[f"{m1}_vs_{m2}_{sentiment}"] = test

# ============= 绘图 =============
def plot_top_words(df, sentiment, method):
    plt.figure(figsize=(10,6))
    colors = ['#1f77b4' if s > 0 else '#d62728' for s in df['Avg_Score']]
    sns.barplot(x='Avg_Score', y='Word', data=df, palette=colors)
    plt.title(f"Top-{TOP_K} Words ({method}, {sentiment})")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/top{TOP_K}_{method}_{sentiment}.png", dpi=300)
    plt.close()

for sentiment in ['negative', 'non-negative']:
    for method in results[sentiment]:
        if not results[sentiment][method].empty:
            plot_top_words(results[sentiment][method], sentiment, method)

# ============= 综合 Top-K (三法融合) =============
for sentiment in ['negative', 'non-negative']:
    combined = pd.concat([methods[m] for m in methods]).query("Sentiment == @sentiment")
    if sentiment == 'negative': combined = combined[combined['Score'] < 0]
    else: combined = combined[combined['Score'] > 0]
    combined_top = (combined.groupby('Word')['Score']
                    .agg(['count', 'mean'])
                    .reset_index()
                    .sort_values('mean', key=lambda x: abs(x), ascending=False)
                    .head(TOP_K))
    plt.figure(figsize=(10,6))
    colors = ['#1f77b4' if s > 0 else '#d62728' for s in combined_top['mean']]
    sns.barplot(x='mean', y='Word', data=combined_top, palette=colors)
    plt.title(f"Combined Top-{TOP_K} Words ({sentiment})")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/combined_top{TOP_K}_{sentiment}.png", dpi=300)
    plt.close()

# ============= 保存文本结果 =============
with open(f"{PLOT_DIR}/rq1_results.txt", "w", encoding="utf-8") as f:
    for key, val in sig_results.items():
        f.write(f"{key}: t-p={val['t_p']:.4f}, w-p={val['w_p']:.4f}\n")
print("\n✅ RQ1 分析完成，结果保存到 outputs/plots/")
