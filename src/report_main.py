# -*- coding: utf-8 -*-
"""生成 docx 的入口：补齐派生数据后调用正文模块。"""
import os
import shutil

import docx
import pandas as pd

import build_report as B
import common as C

COARSE_OF_FINE = {"Explicit": 0, "Implicit": 1, "Dodging": 1, "General": 1, "Deflection": 1,
                  "Partial/half-answer": 1, "Declining to answer": 2,
                  "Claims ignorance": 2, "Clarification": 2}


def prepare():
    dev = pd.read_csv(os.path.join(C.DATA, "qevasion_dev.csv"))
    B.DEV_DIST = dev["clarity"].value_counts().reindex(B.CL).to_dict()

    tr = pd.read_csv(os.path.join(C.DATA, "qevasion_train.csv"))
    counts = tr.groupby(["evasion", "clarity"]).size()
    B.CROSSTAB = []
    B.CROSSTAB_COUNTS = {0: [], 1: [], 2: []}
    for fine in C.EVASION_ORDER:
        cid = COARSE_OF_FINE[fine]
        n = int(counts.get((fine, B.CL[cid]), 0))
        B.CROSSTAB.append([fine, B.CL[cid], n])
        for k in B.CROSSTAB_COUNTS:
            B.CROSSTAB_COUNTS[k].append(n if k == cid else 0)

    s = B.j("summary_tfidf.json")
    if s:
        B.TF_FEATURES = s["n_features"]
    cfg = B.j("train_config.json")
    if cfg:
        B.TRAIN_CFG = cfg
    p = os.path.join(B.RES, "train_bert_clarity.log")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if "best epoch=" in line:
                B.BEST_EPOCH = int(line.split("best epoch=")[1].split()[0])
    if os.path.exists(os.path.join(B.FIG, "fig3_confusion_bert_clarity_test.png")):
        B.FIG_CONF = "fig3_confusion_bert_clarity_test.png"


def main():
    for need, val in [("BERT dev", B.BT_D), ("BERT test", B.BT_T), ("extension", B.EXT), ("error cases", B.ERR)]:
        if val is None:
            raise SystemExit("缺少结果文件：%s，先把实验跑完再生成报告" % need)
    prepare()
    shutil.copy(os.path.join(B.WORK, "tpl_exam.docx"), B.OUT)
    doc = docx.Document(B.OUT)
    B.fill_header(doc)
    B.clear_placeholders(doc)
    import report_body
    report_body.write(doc, B)
    doc.save(B.OUT)
    print("saved", B.OUT)


if __name__ == "__main__":
    main()
