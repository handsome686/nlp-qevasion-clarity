# -*- coding: utf-8 -*-
"""扩展：标签层级分析 + 粗粒度/细粒度/层级分类对比。"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import common as C

COARSE_OF_FINE = {
    "Explicit": 0,
    "Implicit": 1, "Dodging": 1, "General": 1, "Deflection": 1, "Partial/half-answer": 1,
    "Declining to answer": 2, "Claims ignorance": 2, "Clarification": 2,
}
FINE_OF_COARSE = {k: [i for i, n in enumerate(C.EVASION_ORDER) if COARSE_OF_FINE[n] == k] for k in (0, 1, 2)}


def consistency():
    tr = C.load_split("train")
    dev = C.load_split("dev")
    df = pd.concat([tr, dev])
    ct = pd.crosstab(df["evasion"], df["clarity"]).reindex(index=C.EVASION_ORDER, columns=C.CLARITY_NAMES).fillna(0).astype(int)

    # 每个细标签的粗标签分布 -> 是否唯一
    unique = (ct > 0).sum(axis=1)
    rate = float((unique == 1).mean())
    # 条件熵 H(粗|细)
    p = ct.values / ct.values.sum(axis=1, keepdims=True).clip(min=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    out = {
        "n": int(len(df)),
        "unique_mapping_rate": round(rate, 4),
        "cond_entropy_bits": round(float(h.mean()), 4),
        "fine_per_coarse": {C.CLARITY_NAMES[k]: len(v) for k, v in FINE_OF_COARSE.items()},
        "table": ct.reset_index().rename(columns={"evasion": "细粒度标签"}).to_dict("records"),
    }
    print("细->粗 唯一映射比例=%.4f, 平均条件熵=%.4f bit" % (rate, h.mean()))
    return out


def tfidf_variants():
    tr, dev = C.load_split("train"), C.load_split("dev")
    tr = tr[tr["evasion_id"] >= 0]
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=200000,
                          sublinear_tf=True, stop_words="english")
    x_tr = vec.fit_transform(C.joint_text(tr))
    x_dev = vec.transform(C.joint_text(dev))

    kw = dict(C=4.0, max_iter=2000, class_weight="balanced", random_state=C.SEED)
    lr_fine = LogisticRegression(**kw).fit(x_tr, tr["evasion_id"].values)
    lr_coarse = LogisticRegression(**kw).fit(x_tr, tr["clarity_id"].values)

    p_fine = lr_fine.predict_proba(x_dev)
    p_coarse = lr_coarse.predict_proba(x_dev)

    y_true_fine = dev["evasion_id"].values
    y_true_coarse = dev["clarity_id"].values

    flat_fine = p_fine.argmax(1)
    coarse_pred = p_coarse.argmax(1)

    # 层级：粗类预测 + 细类概率在该粗类允许的细标签内重归一化
    mask = np.zeros_like(p_fine)
    for k in range(p_fine.shape[0]):
        mask[k, FINE_OF_COARSE[coarse_pred[k]]] = 1.0
    hier = (p_fine * mask).argmax(1)

    res = {}
    res["coarse"] = C.evaluate(y_true_coarse, coarse_pred, C.CLARITY_NAMES, "ext_tfidf_coarse")
    res["flat"] = C.evaluate(y_true_fine, flat_fine, C.EVASION_ORDER, "ext_tfidf_flat9")
    res["hier"] = C.evaluate(y_true_fine, hier, C.EVASION_ORDER, "ext_tfidf_hier9")

    # 细类预测反推粗类，与真实粗类比较：扁平模型的层级一致性
    derived_flat = np.array([COARSE_OF_FINE[C.EVASION_ORDER[i]] for i in flat_fine])
    derived_hier = np.array([COARSE_OF_FINE[C.EVASION_ORDER[i]] for i in hier])
    res["flat"]["derived_coarse_acc"] = round(float((derived_flat == y_true_coarse).mean()), 4)
    res["hier"]["derived_coarse_acc"] = round(float((derived_hier == y_true_coarse).mean()), 4)
    res["coarse"]["derived_coarse_acc"] = round(float((coarse_pred == y_true_coarse).mean()), 4)
    print("扁平反推粗类 acc=%.4f, 层级反推粗类 acc=%.4f" % (
        res["flat"]["derived_coarse_acc"], res["hier"]["derived_coarse_acc"]))

    pd.DataFrame({"id": dev["id"], "gold_fine": y_true_fine, "gold_coarse": y_true_coarse,
                  "flat": flat_fine, "hier": hier, "coarse": coarse_pred}).to_csv(
        os.path.join(C.RES, "pred_extension_tfidf.csv"), index=False, encoding="utf-8")
    return res


def bert_variants():
    f_dev = os.path.join(C.RES, "logits_bert_evasion_dev.npy")
    c_dev = os.path.join(C.RES, "logits_bert_clarity_dev.npy")
    if not (os.path.exists(f_dev) and os.path.exists(c_dev)):
        print("BERT logits 还没生成，跳过")
        return None
    dev = C.load_split("dev")
    dev = dev[dev["evasion_id"] >= 0].reset_index(drop=True)
    lf = np.load(f_dev)
    lc = np.load(c_dev)
    p_fine = np.exp(lf - lf.max(1, keepdims=True))
    p_fine /= p_fine.sum(1, keepdims=True)
    coarse_pred = lc.argmax(1)

    y_true_fine = dev["evasion_id"].values
    y_true_coarse = dev["clarity_id"].values

    mask = np.zeros_like(p_fine)
    for k in range(p_fine.shape[0]):
        mask[k, FINE_OF_COARSE[coarse_pred[k]]] = 1.0
    hier = (p_fine * mask).argmax(1)
    flat = p_fine.argmax(1)

    res = {}
    res["coarse"] = C.evaluate(y_true_coarse, coarse_pred, C.CLARITY_NAMES, "ext_bert_coarse")
    res["flat"] = C.evaluate(y_true_fine, flat, C.EVASION_ORDER, "ext_bert_flat9")
    res["hier"] = C.evaluate(y_true_fine, hier, C.EVASION_ORDER, "ext_bert_hier9")
    der_flat = np.array([COARSE_OF_FINE[C.EVASION_ORDER[i]] for i in flat])
    der_hier = np.array([COARSE_OF_FINE[C.EVASION_ORDER[i]] for i in hier])
    res["flat"]["derived_coarse_acc"] = round(float((der_flat == y_true_coarse).mean()), 4)
    res["hier"]["derived_coarse_acc"] = round(float((der_hier == y_true_coarse).mean()), 4)
    res["coarse"]["derived_coarse_acc"] = round(float((coarse_pred == y_true_coarse).mean()), 4)
    pd.DataFrame({"id": dev["id"], "gold_fine": y_true_fine, "gold_coarse": y_true_coarse,
                  "flat": flat, "hier": hier, "coarse": coarse_pred}).to_csv(
        os.path.join(C.RES, "pred_extension_bert.csv"), index=False, encoding="utf-8")
    return res


if __name__ == "__main__":
    out = {"consistency": consistency(), "tfidf": tfidf_variants()}
    b = bert_variants()
    if b:
        out["bert"] = b
    with open(os.path.join(C.RES, "summary_extension.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("扩展实验完成")
