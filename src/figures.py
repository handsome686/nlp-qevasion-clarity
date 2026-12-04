# -*- coding: utf-8 -*-
"""生成报告用的统计图（全部从 results/ 与 data/ 读，不手抄）。"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

COLORS = ["#c0504d", "#8064a2", "#4f81bd", "#9bbb59", "#f79646", "#2c4d75", "#7f7f7f", "#d99694", "#c3d69b"]
COARSE_COLORS = ["#c0504d", "#e6b800", "#4f81bd"]


def fig_label_dist():
    tr = pd.concat([C.load_split("train"), C.load_split("dev")])
    te = C.load_split("test")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))

    c = tr["clarity"].value_counts().reindex(C.CLARITY_NAMES)
    axes[0].bar(C.CLARITY_NAMES, c.values, color=COARSE_COLORS, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(c.values):
        axes[0].text(i, v + 30, "%d\n(%.1f%%)" % (v, v / c.sum() * 100), ha="center", fontsize=7.5)
    axes[0].set_title("粗粒度标签（训练集 %d 条）" % c.sum(), fontsize=9)
    axes[0].set_ylabel("样本数", fontsize=8)
    axes[0].tick_params(labelsize=7.5)
    axes[0].set_ylim(0, c.max() * 1.25)

    e = tr["evasion"].value_counts().reindex(C.EVASION_ORDER)
    axes[1].barh(range(len(e))[::-1], e.values, color=COLORS, edgecolor="black", linewidth=0.5)
    axes[1].set_yticks(range(len(e))[::-1])
    axes[1].set_yticklabels(e.index, fontsize=7)
    for i, v in zip(range(len(e))[::-1], e.values):
        axes[1].text(v + 8, i, str(v), va="center", fontsize=7)
    axes[1].set_title("细粒度标签（同上）", fontsize=9)
    axes[1].set_xlabel("样本数", fontsize=8)
    axes[1].tick_params(labelsize=7)
    axes[1].set_xlim(0, e.max() * 1.15)
    fig.tight_layout()
    p = os.path.join(C.FIG, "fig1_label_dist.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_length():
    tr = pd.concat([C.load_split("train"), C.load_split("dev")])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    bins = np.linspace(0, tr["ans_len"].quantile(0.98), 40)
    for i, name in enumerate(C.CLARITY_NAMES):
        sub = tr[tr["clarity"] == name]["ans_len"]
        axes[0].hist(sub, bins=bins, alpha=0.55, label="%s (中位 %d)" % (name, int(sub.median())),
                     color=COARSE_COLORS[i], edgecolor="none")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("回答词数", fontsize=8)
    axes[0].set_ylabel("样本数", fontsize=8)
    axes[0].legend(fontsize=6.5, frameon=False)
    axes[0].set_title("按粗粒度标签分组的回答长度", fontsize=9)
    axes[0].tick_params(labelsize=7)

    data = [tr[tr["clarity"] == n]["ans_len"].values for n in C.CLARITY_NAMES]
    bp = axes[1].boxplot(data, tick_labels=["Clear\nReply", "Ambivalent", "Clear\nNon-Reply"],
                         patch_artist=True, widths=0.5, showfliers=False)
    for patch, col in zip(bp["boxes"], COARSE_COLORS):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    for med in bp["medians"]:
        med.set_color("black")
    axes[1].set_ylabel("回答词数", fontsize=8)
    axes[1].set_title("长度箱线图（去掉离群点）", fontsize=9)
    axes[1].tick_params(labelsize=7)
    fig.tight_layout()
    p = os.path.join(C.FIG, "fig2_answer_len.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_confusion(tag="bert_clarity_test"):
    f = os.path.join(C.RES, "confusion_%s.csv" % tag)
    if not os.path.exists(f):
        tag = "tfidf_test"
        f = os.path.join(C.RES, "confusion_%s.csv" % tag)
    cm = pd.read_csv(f, index_col=0)
    m = cm.values.astype(float)
    row = m.sum(1, keepdims=True)
    mnorm = np.divide(m, row, out=np.zeros_like(m), where=row > 0)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(mnorm, cmap="Reds", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, "%d\n%.2f" % (m[i, j], mnorm[i, j]), ha="center", va="center",
                    fontsize=7, color="white" if mnorm[i, j] > 0.55 else "black")
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels(["Clear\nReply", "Ambivalent", "Clear\nNon-Reply"], fontsize=7.5)
    ax.set_yticks(range(m.shape[0]))
    ax.set_yticklabels(["Clear Reply", "Ambivalent", "Clear Non-Reply"], fontsize=7.5)
    ax.set_xlabel("预测", fontsize=8)
    ax.set_ylabel("真实", fontsize=8)
    ax.set_title("测试集混淆矩阵（行归一化，%s）" % tag, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p = os.path.join(C.FIG, "fig3_confusion_%s.png" % tag)
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_transfer():
    f = os.path.join(C.RES, "summary_transfer_tfidf.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f, encoding="utf-8"))
    keys = [("reuse", "直接复用"), ("adapt", "源+800适配"), ("target_only", "仅目标域800")]
    labels = [k[1] for k in keys]
    acc = [d[k[0]]["accuracy"] for k in keys]
    f1 = [d[k[0]]["macro_f1"] for k in keys]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.bar(x - 0.19, acc, 0.36, label="Accuracy", color="#4f81bd", edgecolor="black", linewidth=0.4)
    ax.bar(x + 0.19, f1, 0.36, label="Macro-F1", color="#c0504d", edgecolor="black", linewidth=0.4)
    for xi, a, b in zip(x, acc, f1):
        ax.text(xi - 0.19, a + 0.015, "%.3f" % a, ha="center", fontsize=6.5)
        ax.text(xi + 0.19, b + 0.015, "%.3f" % b, ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("分数", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("QNLI 目标域上的三种设置（TF-IDF）", fontsize=9)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    p = os.path.join(C.FIG, "fig4_transfer.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_extension():
    f = os.path.join(C.RES, "summary_extension.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f, encoding="utf-8"))
    groups = [("粗粒度 3 类", "coarse"), ("扁平 9 类", "flat"), ("层级 3→9", "hier")]
    has_bert = "bert" in d
    ncol = 2 if has_bert else 1
    fig, axes = plt.subplots(1, ncol, figsize=(8.8 if ncol == 2 else 5.0, 2.9), squeeze=False)
    axes = axes[0]
    for ax, src, title in [(axes[0], "tfidf", "TF-IDF + LR")] + ([(axes[1], "bert", "BERT 微调")] if has_bert else []):
        if src not in d:
            ax.axis("off")
            continue
        f1 = [d[src][k]["macro_f1"] for _, k in groups]
        acc = [d[src][k]["accuracy"] for _, k in groups]
        x = np.arange(len(groups))
        ax.bar(x - 0.19, acc, 0.36, label="Accuracy", color="#4f81bd", edgecolor="black", linewidth=0.4)
        ax.bar(x + 0.19, f1, 0.36, label="Macro-F1", color="#c0504d", edgecolor="black", linewidth=0.4)
        for xi, a, b in zip(x, acc, f1):
            ax.text(xi - 0.19, a + 0.01, "%.3f" % a, ha="center", fontsize=6.2)
            ax.text(xi + 0.19, b + 0.01, "%.3f" % b, ha="center", fontsize=6.2)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=7)
        ax.set_ylim(0, 0.85)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    p = os.path.join(C.FIG, "fig5_extension.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_train_curve(tag="bert_clarity"):
    f = os.path.join(C.RES, "train_%s.log" % tag)
    if not os.path.exists(f):
        return None
    txt = open(f, encoding="utf-8").read().splitlines()
    loss = []
    ep_f1 = []
    for line in txt:
        m = re.search(r"step (\d+)/\d+ loss=([0-9.]+)", line)
        if m:
            loss.append(float(m.group(2)))
        m2 = re.search(r"ep(\d+) done in ([0-9.]+)s dev macro-F1=([0-9.]+)", line)
        if m2:
            ep_f1.append((int(m2.group(1)), float(m2.group(3))))
    if not loss:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(range(1, len(loss) + 1), loss, color="#4f81bd", linewidth=1.2, label="训练损失（每 100 步平均）")
    ax.set_xlabel("训练步数 / 100", fontsize=8)
    ax.set_ylabel("交叉熵损失", fontsize=8)
    ax.tick_params(labelsize=7)
    ax2 = ax.twinx()
    if ep_f1:
        import re as _re
        m = _re.search(r"train=(\d+)", txt[0])
        total_steps = 388.0
        xs = [ep * total_steps / 100.0 for ep, _ in ep_f1]
        ax2.plot(xs, [v for _, v in ep_f1], "o--", color="#c0504d", markersize=4, label="dev Macro-F1（每轮末）")
        ax2.set_ylabel("dev Macro-F1", fontsize=8)
        ax2.set_ylim(0.45, 0.72)
        for x, (ep, v) in zip(xs, ep_f1):
            ax2.text(x - 0.25, v + 0.012, "%.3f" % v, fontsize=6.5, color="#c0504d")
    ax2.tick_params(labelsize=7)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=6.5, frameon=False, loc="lower left")
    ax.set_title("BERT 微调过程（%s）" % tag, fontsize=9)
    fig.tight_layout()
    p = os.path.join(C.FIG, "fig6_train_%s.png" % tag)
    fig.savefig(p)
    plt.close(fig)
    return p


if __name__ == "__main__":
    for fn in [fig_label_dist, fig_length, fig_confusion, fig_transfer, fig_extension, fig_train_curve]:
        try:
            print(fn.__name__, fn())
        except Exception as e:
            print(fn.__name__, "FAIL", repr(e))
