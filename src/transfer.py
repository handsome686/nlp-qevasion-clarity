# -*- coding: utf-8 -*-
"""跨场景迁移：QEvasion(源) -> QNLI(目标)。直接复用 / 少量标注适配 / 仅目标域。"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import common as C

SUBSET = [0, 2]          # 目标域只映射到 Clear Reply / Clear Non-Reply
SUB_NAMES = ["Clear Reply", "Clear Non-Reply"]


def qnli_text(df):
    return (df["question"].fillna("") + " [SEP] " + df["sentence"].fillna("")).tolist()


def report(tag, gold, pred, extra=None):
    out = C.evaluate(gold, pred, SUB_NAMES, tag, labels=SUBSET)
    dist = pd.Series(pred).value_counts(normalize=True).sort_index()
    out["pred_dist"] = {C.CLARITY_NAMES[int(k)]: round(float(v), 4) for k, v in dist.items()}
    if extra:
        out.update(extra)
    with open(os.path.join(C.RES, "metrics_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  [%s] acc=%.4f macroF1=%.4f 预测分布=%s" % (tag, out["accuracy"], out["macro_f1"], out["pred_dist"]))
    return out


def tfidf_transfer():
    src = C.load_split("train")
    adapt = pd.read_csv(os.path.join(C.DATA, "qnli_adapt800.csv"))
    tgt = pd.read_csv(os.path.join(C.DATA, "qnli_target_test.csv"))

    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                          max_features=200000, sublinear_tf=True, stop_words="english")

    # T1 直接复用：源域模型直接预测目标域
    x_src = vec.fit_transform(C.joint_text(src))
    lr_src = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=C.SEED)
    lr_src.fit(x_src, src["clarity_id"].values)
    x_tgt = vec.transform(qnli_text(tgt))
    p1 = lr_src.predict(x_tgt)
    r1 = report("transfer_tfidf_reuse", tgt["clarity_id"].values, p1)

    # T2 源域 + 800 条目标域标注一起训练
    x_ad = vec.transform(qnli_text(adapt))
    from scipy.sparse import vstack
    x_mix = vstack([x_src, x_ad])
    y_mix = np.concatenate([src["clarity_id"].values, adapt["clarity_id"].values])
    lr_mix = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=C.SEED)
    lr_mix.fit(x_mix, y_mix)
    p2 = lr_mix.predict(x_tgt)
    r2 = report("transfer_tfidf_adapt", tgt["clarity_id"].values, p2)

    # T3 只用目标域 800 条
    lr_tgt = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=C.SEED)
    lr_tgt.fit(x_ad, adapt["clarity_id"].values)
    p3 = lr_tgt.predict(x_tgt)
    r3 = report("transfer_tfidf_targetonly", tgt["clarity_id"].values, p3)

    pd.DataFrame({"gold": tgt["clarity_id"].values, "reuse": p1, "adapt": p2,
                  "target_only": p3, "question": tgt["question"],
                  "sentence": tgt["sentence"]}).to_csv(
        os.path.join(C.RES, "pred_transfer_tfidf.csv"), index=False, encoding="utf-8")

    res = {"reuse": r1, "adapt": r2, "target_only": r3}
    with open(os.path.join(C.RES, "summary_transfer_tfidf.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tfidf", choices=["tfidf"])
    p.parse_args()
    tfidf_transfer()


if __name__ == "__main__":
    main()
