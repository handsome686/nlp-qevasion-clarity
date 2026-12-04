# -*- coding: utf-8 -*-
"""整理 QEvasion 与 QNLI，落盘成统一格式的 csv。"""
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data")
SEED = 42

CLARITY2ID = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
CLARITY_NAMES = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

EVASION_ORDER = [
    "Explicit", "Implicit", "Dodging", "General", "Deflection",
    "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification",
]
EVASION2ID = {n: i for i, n in enumerate(EVASION_ORDER)}


def norm(s):
    s = str(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_qevasion():
    tr = pd.read_parquet(os.path.join(RAW, "train-00000-of-00001.parquet"))
    te = pd.read_parquet(os.path.join(RAW, "test-00000-of-00001.parquet"))
    df = pd.concat([tr.assign(src="train"), te.assign(src="test")], ignore_index=True)

    df["question"] = df["interview_question"].map(norm)
    df["answer"] = df["interview_answer"].map(norm)
    df["clarity"] = df["clarity_label"].map(norm)
    df["evasion"] = df["evasion_label"].map(norm)

    before = len(df)
    df = df[(df["question"].str.len() > 0) & (df["answer"].str.len() > 0)]
    # 官方 test 划分只标了 clarity_label，evasion_label 为空，保留并用 -1 占位
    df = df[df["clarity"].isin(CLARITY2ID.keys())]
    df = df.reset_index(drop=True)
    print("QEvasion raw=%d kept=%d (fine-label missing: %d)"
          % (before, len(df), (~df["evasion"].isin(EVASION2ID.keys())).sum()))

    df["clarity_id"] = df["clarity"].map(CLARITY2ID)
    df["evasion_id"] = df["evasion"].map(EVASION2ID).fillna(-1).astype(int)
    df["ans_len"] = df["answer"].str.split().map(len)
    df["q_len"] = df["question"].str.split().map(len)
    df["id"] = ["qe_%05d" % i for i in range(len(df))]

    # 官方 train 内部按 9:1 分层切出 dev，官方 test 作为测试集
    rng = pd.Series(range(len(df)))
    train_part = df[df["src"] == "train"].copy()
    test_part = df[df["src"] == "test"].copy()

    frac = train_part.groupby(["clarity_id", "evasion_id"], group_keys=False)
    dev_idx = frac.apply(lambda g: g.sample(frac=0.1, random_state=SEED), include_groups=False).index
    dev = train_part.loc[dev_idx].copy()
    train = train_part.drop(index=dev_idx).copy()
    print("train=%d dev=%d test=%d" % (len(train), len(dev), len(test_part)))

    cols = ["id", "question", "answer", "clarity", "clarity_id", "evasion",
            "evasion_id", "president", "date", "q_len", "ans_len"]
    train[cols].to_csv(os.path.join(OUT, "qevasion_train.csv"), index=False, encoding="utf-8")
    dev[cols].to_csv(os.path.join(OUT, "qevasion_dev.csv"), index=False, encoding="utf-8")
    test_part[cols].to_csv(os.path.join(OUT, "qevasion_test.csv"), index=False, encoding="utf-8")

    meta = {
        "clarity2id": CLARITY2ID,
        "clarity_names": CLARITY_NAMES,
        "evasion_order": EVASION_ORDER,
        "evasion2id": EVASION2ID,
        "split_sizes": {"train": len(train), "dev": len(dev), "test": len(test_part)},
        "seed": SEED,
    }
    with open(os.path.join(OUT, "label_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    ct = pd.crosstab(df.loc[df["evasion_id"] >= 0, "evasion"],
                     df.loc[df["evasion_id"] >= 0, "clarity"])
    ct = ct.reindex(index=EVASION_ORDER, columns=CLARITY_NAMES).fillna(0).astype(int)
    ct.to_csv(os.path.join(OUT, "crosstab_fine_coarse.csv"), encoding="utf-8")
    print(ct)


def build_qnli():
    src = os.path.join(ROOT, "data", "qnli")
    os.makedirs(src, exist_ok=True)
    tr = pd.read_parquet(os.path.join(src, "train-00000-of-00001.parquet"))
    va = pd.read_parquet(os.path.join(src, "validation-00000-of-00001.parquet"))
    # QNLI: 0=entailment(句子里含答案) 1=not_entailment
    # 语义对齐：entailment -> Clear Reply；not_entailment -> Clear Non-Reply
    map2 = {0: 0, 1: 2}
    for name, d in [("train", tr), ("validation", va)]:
        d = d.copy()
        d["question"] = d["question"].map(norm)
        d["sentence"] = d["sentence"].map(norm)
        d = d[(d["question"].str.len() > 0) & (d["sentence"].str.len() > 0)]
        d["clarity_id"] = d["label"].map(map2)
        d["clarity"] = d["clarity_id"].map({0: "Clear Reply", 2: "Clear Non-Reply"})
        d = d.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        d[["question", "sentence", "label", "clarity_id", "clarity"]].to_csv(
            os.path.join(OUT, "qnli_%s.csv" % name), index=False, encoding="utf-8")
        print("QNLI", name, len(d), d["clarity"].value_counts().to_dict())

    # 目标域标注样本 800 条用于适配，目标域测试 2000 条
    tr = pd.read_csv(os.path.join(OUT, "qnli_train.csv"))
    va = pd.read_csv(os.path.join(OUT, "qnli_validation.csv"))
    tr.head(800).to_csv(os.path.join(OUT, "qnli_adapt800.csv"), index=False, encoding="utf-8")
    va.head(2000).to_csv(os.path.join(OUT, "qnli_target_test.csv"), index=False, encoding="utf-8")
    print("adapt800 / target_test2000 已生成")


if __name__ == "__main__":
    build_qevasion()
    build_qnli()
