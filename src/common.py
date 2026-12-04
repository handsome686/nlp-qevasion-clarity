# -*- coding: utf-8 -*-
"""公共：路径、随机种子、指标落盘。"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

SEED = 42
CLARITY_NAMES = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION_ORDER = [
    "Explicit", "Implicit", "Dodging", "General", "Deflection",
    "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification",
]


def load_split(name):
    return pd.read_csv(os.path.join(DATA, "qevasion_%s.csv" % name))


def joint_text(df):
    """把 question 与 answer 拼成一条输入，两个 [SEP] 保留角色边界。"""
    return (df["question"].fillna("") + " [SEP] " + df["answer"].fillna("")).tolist()


def evaluate(y_true, y_pred, names, tag, labels=None):
    """算 accuracy / macro-F1 / 类别级 P R F1，落盘 json 与 csv。

    labels 给出参与评估的原始类别编号；names 与之一一对应。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = list(range(len(names)))

    acc = accuracy_score(y_true, y_pred)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    w_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    out = {
        "tag": tag,
        "n": int(len(y_true)),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(w_f1), 4),
        "classes": names,
        "per_class": [
            {"class": n, "precision": round(float(pp), 4), "recall": round(float(rr), 4),
             "f1": round(float(ff), 4), "support": int(ss)}
            for n, pp, rr, ff, ss in zip(names, p, r, f, s)
        ],
        "confusion": cm.tolist(),
    }
    with open(os.path.join(RES, "metrics_%s.json" % tag), "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=2)
    pd.DataFrame(cm, index=names, columns=names).to_csv(
        os.path.join(RES, "confusion_%s.csv" % tag), encoding="utf-8")
    print("[%s] n=%d acc=%.4f macroF1=%.4f" % (tag, len(y_true), acc, macro_f1))
    return out
