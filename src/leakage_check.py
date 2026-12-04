# -*- coding: utf-8 -*-
"""量化三条泄漏：(1) 完全重复的问答对；(2) 测试集里重复出现于训练集的比例；
(3) 按访谈分组重新划分后 TF-IDF 的结果。"""
import json
import os

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

import common as C


def main():
    tr, dev, te = C.load_split("train"), C.load_split("dev"), C.load_split("test")
    allrows = pd.concat([tr, dev, te])
    key = allrows["question"] + "\u0001" + allrows["answer"]

    dup_rows = int(key.duplicated().sum())
    uniq = key.nunique()
    conflicts = int((allrows.assign(k=key).groupby("k")["clarity"].nunique() > 1).sum())

    tr_key = set(tr["question"] + "\u0001" + tr["answer"])
    te_hit = float((te["question"] + "\u0001" + te["answer"]).isin(tr_key).mean())

    out = {
        "rows": int(len(allrows)),
        "unique_pairs": int(uniq),
        "duplicate_rows": dup_rows,
        "duplicate_rate": round(dup_rows / len(allrows), 4),
        "conflict_pairs": conflicts,
        "test_exact_seen_in_train": round(te_hit, 4),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))

    # 按访谈（url）分组重新划分：80% 访谈训练，20% 访谈测试
    labeled = pd.concat([tr, dev]).reset_index(drop=True)
    raw = pd.read_parquet(os.path.join(C.DATA, "raw", "train-00000-of-00001.parquet")).reset_index(drop=True)
    raw["id"] = ["qe_%05d" % i for i in range(len(raw))]
    url_map = raw.set_index("id")["url"]
    labeled["url"] = labeled["id"].map(url_map)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=C.SEED)
    g_tr, g_te = next(gss.split(labeled, groups=labeled["url"]))
    a, b = labeled.iloc[g_tr], labeled.iloc[g_te]
    print("group split: train=%d test=%d, 访谈重叠=%d, 行重复重叠=%.4f"
          % (len(a), len(b), len(set(a["url"]) & set(b["url"])),
             float((b["question"] + "\u0001" + b["answer"]).isin(set(a["question"] + "\u0001" + a["answer"])).mean())))

    pipe = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=200000,
                           sublinear_tf=True, stop_words="english")
    xa = pipe.fit_transform(C.joint_text(a))
    xb = pipe.transform(C.joint_text(b))
    lr = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=C.SEED)
    lr.fit(xa, a["clarity_id"].values)
    pred = lr.predict(xb)
    m = C.evaluate(b["clarity_id"].values, pred, C.CLARITY_NAMES, "tfidf_group_split")
    out["group_split"] = {"n_train": int(len(a)), "n_test": int(len(b)),
                          "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
    with open(os.path.join(C.RES, "leakage.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
