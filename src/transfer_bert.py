# -*- coding: utf-8 -*-
"""迁移实验的 BERT 版本：直接复用 / 800 条目标域继续微调 / 仅目标域训练。"""
import json
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

import common as C

BASE = os.path.join(C.ROOT, "models", "bert-base-uncased")
SRC = os.path.join(C.ROOT, "models", "bert_clarity")
SUBSET = [0, 2]
SUB_NAMES = ["Clear Reply", "Clear Non-Reply"]


class QPair(Dataset):
    def __init__(self, q, s, y, tok, max_len=256):
        self.enc = tok(list(q), list(s), truncation=True, max_length=max_len, padding=False)
        self.y = None if y is None else list(y)

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.y is not None:
            item["labels"] = torch.tensor(int(self.y[i]))
        return item


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "attention_mask": [], "token_type_ids": []}
    for b in batch:
        k = n - len(b["input_ids"])
        out["input_ids"].append(torch.cat([b["input_ids"], torch.full((k,), pad_id, dtype=torch.long)]))
        out["attention_mask"].append(torch.cat([b["attention_mask"], torch.zeros(k, dtype=torch.long)]))
        out["token_type_ids"].append(torch.cat([b["token_type_ids"], torch.zeros(k, dtype=torch.long)]))
    o = {k: torch.stack(v) for k, v in out.items()}
    if "labels" in batch[0]:
        o["labels"] = torch.stack([b["labels"] for b in batch])
    return o


def loader(df, tok, bs, shuffle, with_y=True):
    ds = QPair(df["question"].values, df["sentence"].values,
               df["clarity_id"].values if with_y else None, tok)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle,
                      collate_fn=lambda b: collate(b, tok.pad_token_id))


@torch.no_grad()
def predict(model, ld, device):
    model.eval()
    outs = []
    for batch in ld:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        outs.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(outs)


def finetune(model, ld, epochs, lr, device, tag, log_path):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = max(1, len(ld) * epochs)
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    log = open(log_path, "a", encoding="utf-8")
    model.train()
    for ep in range(1, epochs + 1):
        run = 0.0
        for i, batch in enumerate(ld):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=False):
                loss = model(**batch).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            run += loss.item()
        msg = "  [%s] ep%d loss=%.4f" % (tag, ep, run / len(ld))
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
    log.close()


def report(tag, gold, pred):
    out = C.evaluate(gold, pred, SUB_NAMES, tag, labels=SUBSET)
    dist = pd.Series(pred).value_counts(normalize=True).sort_index()
    out["pred_dist"] = {C.CLARITY_NAMES[int(k)]: round(float(v), 4) for k, v in dist.items()}
    with open(os.path.join(C.RES, "metrics_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  [%s] acc=%.4f macroF1=%.4f 分布=%s" % (tag, out["accuracy"], out["macro_f1"], out["pred_dist"]))
    return out


def main():
    torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(SRC)
    adapt = pd.read_csv(os.path.join(C.DATA, "qnli_adapt800.csv"))
    tgt = pd.read_csv(os.path.join(C.DATA, "qnli_target_test.csv"))
    tgt_ld = loader(tgt, tok, 32, False, with_y=False)
    gold = tgt["clarity_id"].values
    log_path = os.path.join(C.RES, "train_bert_transfer.log")
    open(log_path, "w", encoding="utf-8").close()

    # T1 直接复用源域模型
    m = AutoModelForSequenceClassification.from_pretrained(SRC).to(device)
    p1 = predict(m, tgt_ld, device).argmax(-1)
    r1 = report("transfer_bert_reuse", gold, p1)

    # T2 源域模型 + 800 条目标域标注继续微调
    m2 = AutoModelForSequenceClassification.from_pretrained(SRC).to(device)
    ad_ld = loader(adapt, tok, 8, True)
    finetune(m2, ad_ld, 3, 1e-5, device, "adapt", log_path)
    p2 = predict(m2, tgt_ld, device).argmax(-1)
    r2 = report("transfer_bert_adapt", gold, p2)
    m2.save_pretrained(os.path.join(C.ROOT, "models", "bert_adapt"))

    # T3 只用 800 条目标域从预训练权重开始训练
    m3 = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3).to(device)
    finetune(m3, ad_ld, 3, 2e-5, device, "target_only", log_path)
    p3 = predict(m3, tgt_ld, device).argmax(-1)
    r3 = report("transfer_bert_targetonly", gold, p3)

    pd.DataFrame({"gold": gold, "reuse": p1, "adapt": p2, "target_only": p3,
                  "question": tgt["question"], "sentence": tgt["sentence"]}).to_csv(
        os.path.join(C.RES, "pred_transfer_bert.csv"), index=False, encoding="utf-8")
    with open(os.path.join(C.RES, "summary_transfer_bert.json"), "w", encoding="utf-8") as f:
        json.dump({"reuse": r1, "adapt": r2, "target_only": r3}, f, ensure_ascii=False, indent=2)
    print("转移实验(BERT)完成")


if __name__ == "__main__":
    main()
