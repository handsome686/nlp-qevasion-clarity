# -*- coding: utf-8 -*-
"""BERT 句对微调：粗粒度三分类 / 细粒度九分类 / 迁移实验。"""
import argparse
import json
import os
import random
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

import common as C

MODEL_NAME = os.path.join(C.ROOT, "models", "bert-base-uncased")


def set_seed(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, q, a, y, tok, max_len=256):
        self.enc = tok(list(q), list(a), truncation=True, max_length=max_len,
                       padding=False, return_token_type_ids=True)
        self.y = list(y) if y is not None else None

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.y is not None:
            item["labels"] = torch.tensor(int(self.y[i]))
        return item


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "attention_mask": [], "token_type_ids": []}
    for b in batch:
        n = maxlen - len(b["input_ids"])
        out["input_ids"].append(torch.cat([b["input_ids"], torch.full((n,), pad_id, dtype=torch.long)]))
        out["attention_mask"].append(torch.cat([b["attention_mask"], torch.zeros(n, dtype=torch.long)]))
        out["token_type_ids"].append(torch.cat([b["token_type_ids"], torch.zeros(n, dtype=torch.long)]))
    batch_out = {k: torch.stack(v) for k, v in out.items()}
    if "labels" in batch[0]:
        batch_out["labels"] = torch.stack([b["labels"] for b in batch])
    return batch_out


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**batch).logits.float()
        logits_all.append(logits.cpu())
    return torch.cat(logits_all).numpy()


def train(model, tr_loader, dev_loader, epochs, lr, device, tag, log_path):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = max(1, len(tr_loader) * epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    log = open(log_path, "a", encoding="utf-8")

    def say(s):
        print(s)
        log.write(s + "\n")
        log.flush()

    best = {"score": -1, "state": None, "epoch": 0}
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for i, batch in enumerate(tr_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=False):
                loss = model(**batch).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if (i + 1) % 100 == 0:
                say("  [%s] ep%d step %d/%d loss=%.4f" % (tag, ep, i + 1, len(tr_loader), running / (i + 1)))
        dev_logits = predict(model, dev_loader, device)
        dev_pred = dev_logits.argmax(-1)
        from sklearn.metrics import f1_score
        score = f1_score(dev_loader.dataset.y, dev_pred, average="macro")
        say("  [%s] ep%d done in %.1fs dev macro-F1=%.4f" % (tag, ep, time.time() - t0, score))
        if score > best["score"]:
            best = {"score": float(score), "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "epoch": ep}
    model.load_state_dict(best["state"])
    say("  [%s] best epoch=%d dev macro-F1=%.4f" % (tag, best["epoch"], best["score"]))
    log.close()
    return best


def build_loader(df, tok, max_len, batch_size, shuffle, ycol):
    ds = PairDataset(df["question"].values, df["answer"].values if "answer" in df else df["sentence"].values,
                     df[ycol].values if ycol else None, tok, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=lambda b: collate(b, tok.pad_token_id))


def run_clarity(epochs, batch_size, max_len, lr, tag, num_labels=3, label_col="clarity_id",
                out_dir="models/bert_clarity"):
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels).to(device)

    tr, dev, te = C.load_split("train"), C.load_split("dev"), C.load_split("test")
    if num_labels == 9:
        tr = tr[tr["evasion_id"] >= 0]
        dev = dev[dev["evasion_id"] >= 0]
        te = te[te["evasion_id"] >= 0]

    tr_loader = build_loader(tr, tok, max_len, batch_size, True, label_col)
    dev_loader = build_loader(dev, tok, max_len, batch_size * 2, False, label_col)
    te_loader = build_loader(te, tok, max_len, batch_size * 2, False, label_col)

    log_path = os.path.join(C.RES, "train_%s.log" % tag)
    open(log_path, "w", encoding="utf-8").close()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("model=%s epochs=%d batch=%d max_len=%d lr=%s seed=%d train=%d dev=%d test=%d\n"
                % (MODEL_NAME, epochs, batch_size, max_len, lr, C.SEED, len(tr), len(dev), len(te)))
    train(model, tr_loader, dev_loader, epochs, lr, device, tag, log_path)

    names = C.CLARITY_NAMES if num_labels == 3 else C.EVASION_ORDER
    dev_logits = predict(model, dev_loader, device)
    te_logits = predict(model, te_loader, device)
    np.save(os.path.join(C.RES, "logits_%s_dev.npy" % tag), dev_logits)
    np.save(os.path.join(C.RES, "logits_%s_test.npy" % tag), te_logits)

    C.evaluate(dev[label_col].values, dev_logits.argmax(-1), names, tag + "_dev")
    C.evaluate(te[label_col].values, te_logits.argmax(-1), names, tag + "_test")

    pd.DataFrame({"id": dev["id"], "gold": dev[label_col].values,
                  "pred": dev_logits.argmax(-1)}).to_csv(
        os.path.join(C.RES, "pred_%s_dev.csv" % tag), index=False)
    pd.DataFrame({"id": te["id"], "gold": te[label_col].values,
                  "pred": te_logits.argmax(-1)}).to_csv(
        os.path.join(C.RES, "pred_%s_test.csv" % tag), index=False)

    os.makedirs(os.path.join(C.ROOT, out_dir), exist_ok=True)
    model.save_pretrained(os.path.join(C.ROOT, out_dir))
    tok.save_pretrained(os.path.join(C.ROOT, out_dir))
    return model, tok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="clarity", choices=["clarity", "evasion"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    a = p.parse_args()

    if a.task == "clarity":
        run_clarity(a.epochs, a.batch, a.max_len, a.lr, "bert_clarity")
    else:
        run_clarity(a.epochs, a.batch, a.max_len, a.lr, "bert_evasion", num_labels=9,
                    label_col="evasion_id", out_dir="models/bert_evasion")
