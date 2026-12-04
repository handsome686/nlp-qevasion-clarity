# -*- coding: utf-8 -*-
"""数据侧统计：划分、长度、来源重叠（泄漏风险）与截断比例。"""
import json
import os

import pandas as pd

import common as C

out = {}
tr, dev, te = C.load_split("train"), C.load_split("dev"), C.load_split("test")
alltr = pd.concat([tr, dev])

out["sizes"] = {"train": len(tr), "dev": len(dev), "test": len(te)}
out["clarity_dist"] = {
    "train": alltr["clarity"].value_counts().reindex(C.CLARITY_NAMES).to_dict(),
    "test": te["clarity"].value_counts().reindex(C.CLARITY_NAMES).to_dict(),
}
out["evasion_dist"] = alltr["evasion"].value_counts().reindex(C.EVASION_ORDER).to_dict()
out["ans_len"] = {
    "overall_median": float(alltr["ans_len"].median()),
    "overall_mean": round(float(alltr["ans_len"].mean()), 1),
    "by_clarity": {n: {"median": float(alltr[alltr["clarity"] == n]["ans_len"].median()),
                       "mean": round(float(alltr[alltr["clarity"] == n]["ans_len"].mean()), 1)}
                   for n in C.CLARITY_NAMES},
}
out["q_len_median"] = float(alltr["q_len"].median())

# 来源重叠：同一场访谈的段落被随机切到训练/验证两边，构成来源泄漏
raw = pd.read_parquet(os.path.join(C.DATA, "raw", "train-00000-of-00001.parquet")).reset_index(drop=True)
raw_test = pd.read_parquet(os.path.join(C.DATA, "raw", "test-00000-of-00001.parquet"))
raw["id"] = ["qe_%05d" % i for i in range(len(raw))]
meta = raw.set_index("id")

dev_url = meta.loc[dev["id"], "url"]
train_url = set(meta.loc[tr["id"], "url"])
test_url = raw_test["url"].dropna()
out["leakage"] = {
    "dev_rows_interview_seen_in_train": round(float(dev_url.isin(train_url).mean()), 4),
    "test_rows_interview_seen_in_train": round(float(test_url.isin(set(raw["url"])).mean()), 4),
    "test_interviews": int(test_url.nunique()),
    "test_interviews_seen_in_train": round(float(test_url.drop_duplicates().isin(set(raw["url"])).mean()), 4),
    "n_presidents": int(raw["president"].nunique()),
    "president_dist": raw["president"].value_counts().to_dict(),
    "n_interviews": int(raw["url"].nunique()),
}
# 词条长度超过 256 token 的比例（用空格切词近似）
out["frac_gt_256_words"] = round(float((alltr["ans_len"] > 256).mean()), 4)
out["q_plus_a_gt_256"] = round(float(((alltr["ans_len"] + alltr["q_len"]) > 256).mean()), 4)

with open(os.path.join(C.RES, "eda.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
