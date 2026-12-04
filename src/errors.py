# -*- coding: utf-8 -*-
"""从测试集错误里挑候选样本，打印出来人工选五个写进报告。"""
import os

import pandas as pd

import common as C

CL = C.CLARITY_NAMES


def clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + "…"


def main():
    te = pd.read_csv(os.path.join(C.DATA, "qevasion_test.csv"))
    pred = pd.read_csv(os.path.join(C.RES, "pred_bert_clarity_test.csv"))
    df = te.merge(pred[["id", "pred"]], on="id", how="left")
    df["gold_n"] = df["clarity"]
    df["pred_n"] = df["pred"].map(lambda i: CL[int(i)])
    err = df[df["clarity"].map(lambda s: CL.index(s)) != df["pred"]].copy()
    print("错误数", len(err), "/", len(df))

    # 按（真实, 预测）分组，各取最长的两条，方便挑"长而空泛"的
    out = []
    for (g, p), sub in err.groupby(["gold_n", "pred_n"]):
        sub = sub.sort_values("ans_len", ascending=False)
        for _, r in sub.head(2).iterrows():
            out.append(r)
    print("候选", len(out))
    for i, r in enumerate(out):
        print("\n--- #%d  %s -> %s  len=%d  id=%s" % (i, r["gold_n"], r["pred_n"], r["ans_len"], r["id"]))
        print("Q:", clip(r["question"], 160))
        print("A:", clip(r["answer"], 320))
    # 另存全部候选，便于挑选
    pd.DataFrame([{"idx": i, "id": r["id"], "gold": r["gold_n"], "pred": r["pred_n"],
                   "ans_len": int(r["ans_len"]), "question": r["question"], "answer": r["answer"]}
                  for i, r in enumerate(out)]).to_csv(
        os.path.join(C.RES, "error_candidates.csv"), index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
