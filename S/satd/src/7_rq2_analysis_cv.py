#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
7_rq2_analysis_cv.py
跨十折的 RQ2 分析：
评估 LIME / SHAP / BreakDown 解释结果在一致性与差异性上的表现。
"""

import pandas as pd
import os
import numpy as np
from itertools import combinations
from scipy.stats import spearmanr, ttest_ind, wilcoxon
from sklearn.metrics import jaccard_score

EXPLAIN_DIR = "../outputs/explanations"
PLOT_DIR = "../outputs/plots"
os.makedirs(PLOT_DIR, exist_ok=True)

def load_df(file, name):
    path = os.path.join(EXPLAIN_DIR, file)
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df['Method'] = name
    return df

lime_df = load_df("lime_explanations.csv", "LIME")
shap_df = load_df("shap_explanations.csv", "SHAP")
break_df = load_df("breakdown_explanations.csv", "BreakDown")
methods = {"LIME": lime_df, "SHAP": shap_df, "BreakDown": break_df}

# ===== 一致性计算函数 =====
def top_k_words(df, sentiment, k=10):
    sub = df[df['Sentiment'] == sentiment]
    if sentiment == 'negative': sub = sub[sub['Score'] < 0]
    else: sub = sub[sub['Score'] > 0]
    if sub.empty: return []
    return (sub.groupby('Word')['Score']
            .mean()
            .abs()
            .sort_values(ascending=False)
            .head(k)
            .index.tolist())

consistency = {}
for sentiment in ['negative', 'non-negative']:
    print(f"\n=== 一致性分析：{sentiment} ===")
    for (m1, m2) in combinations(methods.keys(), 2):
        top1, top2 = top_k_words(methods[m1], sentiment), top_k_words(methods[m2], sentiment)
        intersect = len(set(top1) & set(top2))
        union = len(set(top1) | set(top2))
        jaccard = intersect / union if union > 0 else 0

        # Spearman 相关
        df1 = methods[m1][methods[m1]['Word'].isin(top1)]
        df2 = methods[m2][methods[m2]['Word'].isin(top1)]
        corr = 0
        if not df1.empty and not df2.empty:
            merged = pd.merge(df1[['Word', 'Score']], df2[['Word', 'Score']], on='Word', suffixes=('_1', '_2'))
            if len(merged) > 2:
                corr, _ = spearmanr(merged['Score_1'], merged['Score_2'])

        consistency[f"{m1}_vs_{m2}_{sentiment}"] = {'Jaccard': jaccard, 'Spearman': corr}
        print(f"{m1} vs {m2}: Jaccard={jaccard:.3f}, Spearman={corr:.3f}")

# ===== 显著性差异 =====
def sig_diff(df1, df2, sentiment):
    s1 = df1[df1['Sentiment'] == sentiment]['Score']
    s2 = df2[df2['Sentiment'] == sentiment]['Score']
    if len(s1) < 2 or len(s2) < 2:
        return None
    t_stat, t_p = ttest_ind(s1, s2, equal_var=False)
    m = min(len(s1), len(s2))
    w_stat, w_p = wilcoxon(s1[:m], s2[:m])
    return {'t_p': t_p, 'w_p': w_p}

sig_results = {}
for sentiment in ['negative', 'non-negative']:
    for (m1, m2) in combinations(methods.keys(), 2):
        res = sig_diff(methods[m1], methods[m2], sentiment)
        if res:
            sig_results[f"{m1}_vs_{m2}_{sentiment}"] = res

# ===== 保存结果 =====
with open(f"{PLOT_DIR}/rq2_results.txt", "w", encoding="utf-8") as f:
    f.write("=== 一致性分析 (Top-k, Spearman) ===\n")
    for k, v in consistency.items():
        f.write(f"{k}: Jaccard={v['Jaccard']:.3f}, Spearman={v['Spearman']:.3f}\n")
    f.write("\n=== 显著性差异检验 ===\n")
    for k, v in sig_results.items():
        f.write(f"{k}: t-p={v['t_p']:.4f}, w-p={v['w_p']:.4f}\n")

print("\n✅ RQ2 分析完成，结果保存到 outputs/plots/rq2_results.txt")
