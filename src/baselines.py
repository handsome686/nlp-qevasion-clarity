# -*- coding: utf-8 -*-
"""多数类基线 + TF-IDF 逻辑回归。"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import common as C

SEED = C.SEED


def main():
    tr = C.load_split("train")
    dev = C.load_split("dev")
    te = C.load_split("test")

    x_tr, x_dev, x_te = C.joint_text(tr), C.joint_text(dev), C.joint_text(te)
    y_tr, y_dev, y_te = tr["clarity_id"].values, dev["clarity_id"].values, te["clarity_id"].values

    # --- 多数类基线 ---
    majority = pd.Series(y_tr).value_counts().idxmax()
    m_dev = C.evaluate(y_dev, np.full_like(y_dev, majority), C.CLARITY_NAMES, "majority_dev")
    m_te = C.evaluate(y_te, np.full_like(y_te, majority), C.CLARITY_NAMES, "majority_test")
    print("majority class:", C.CLARITY_NAMES[majority])

    # --- TF-IDF + LR ---
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                  max_features=200000, sublinear_tf=True,
                                  stop_words="english")),
        ("lr", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced",
                                  random_state=SEED)),
    ])
    pipe.fit(x_tr, y_tr)
    pred_dev = pipe.predict(x_dev)
    pred_te = pipe.predict(x_te)
    t_dev = C.evaluate(y_dev, pred_dev, C.CLARITY_NAMES, "tfidf_dev")
    t_te = C.evaluate(y_te, pred_te, C.CLARITY_NAMES, "tfidf_test")

    pd.DataFrame({"id": dev["id"], "text_q": dev["question"], "text_a": dev["answer"],
                  "gold": y_dev, "pred": pred_dev}).to_csv(
        os.path.join(C.RES, "pred_tfidf_dev.csv"), index=False, encoding="utf-8")
    pd.DataFrame({"id": te["id"], "text_q": te["question"], "text_a": te["answer"],
                  "gold": y_te, "pred": pred_te}).to_csv(
        os.path.join(C.RES, "pred_tfidf_test.csv"), index=False, encoding="utf-8")

    # 特征数量记录，写报告用
    summary = {
        "n_features": int(len(pipe.named_steps["tfidf"].vocabulary_)),
        "majority_class": C.CLARITY_NAMES[int(majority)],
        "dev": {"accuracy": t_dev["accuracy"], "macro_f1": t_dev["macro_f1"]},
        "test": {"accuracy": t_te["accuracy"], "macro_f1": t_te["macro_f1"]},
        "majority_dev": {"accuracy": m_dev["accuracy"], "macro_f1": m_dev["macro_f1"]},
        "majority_test": {"accuracy": m_te["accuracy"], "macro_f1": m_te["macro_f1"]},
    }
    with open(os.path.join(C.RES, "summary_tfidf.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
