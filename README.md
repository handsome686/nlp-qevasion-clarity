# QEvasion 回答清晰度分类与跨场景迁移

深圳大学《自然语言处理》期末大作业的代码与结果。
任务：给定一个提问和一段回答，判断回答的清晰度（Clear Reply / Ambivalent / Clear Non-Reply），
并把同一套流程迁移到 QNLI（entailment / not_entailment）。

仓库地址：<https://github.com/handsome686/nlp-qevasion-clarity>

仓库里放了 `src/`（全部脚本）、`results/`（指标、混淆矩阵、逐条预测）、`figures/`（报告配图）、
`data/label_meta.json` 与 `data/crosstab_fine_coarse.csv`（标签定义与映射统计），以及报告正文
`2025150283_陈彬_自然语言处理大作业.docx` / `.pdf`。
原始数据和 BERT 权重没有入库，按下面“数据”一节重新下载即可。

## 环境

- Windows 10/11，Python 3.11
- torch 2.6.0+cu124（CPU 也能跑，只是慢）
- transformers 4.46.3、scikit-learn 1.9、pandas 2.3、numpy 1.26、matplotlib 3.11

```bash
pip install torch transformers scikit-learn pandas numpy matplotlib pyarrow
```

## 数据

脚本里已经写了自动下载（走 hf-mirror 镜像，HF 主站在国内直连不通）：

```bash
python src/prepare.py      # 下载 QEvasion + QNLI，生成 data/*.csv
```

数据来源：
- QEvasion: https://huggingface.co/datasets/ailsntua/QEvasion
- QNLI (GLUE): https://huggingface.co/datasets/nyu-mll/glue

模型权重 `bert-base-uncased` 需要放在 `models/bert-base-uncased/`。国内建议从
ModelScope 拉（实测 11 MB/s，hf-mirror 只有 0.2 MB/s）：

```bash
# 手动下载下面几个文件到 models/bert-base-uncased/
# https://modelscope.cn/models/AI-ModelScope/bert-base-uncased/resolve/master/model.safetensors
# 同目录下的 config.json / vocab.txt / tokenizer.json / tokenizer_config.json
```

## 运行顺序

```bash
python src/prepare.py        # 划分数据
python src/eda.py            # 数据统计、来源重叠
python src/baselines.py      # 多数类基线 + TF-IDF 逻辑回归
python src/bert_finetune.py --task clarity --epochs 3 --batch 8 --max_len 256 --lr 3e-5
python src/transfer.py       # QNLI 迁移（TF-IDF）
python src/transfer_bert.py  # QNLI 迁移（BERT）
python src/extension.py      # 标签层级扩展
python src/errors.py         # 误判样本候选
python src/figures.py        # 生成图表
python src/build_report.py   # 生成 docx 报告
```

`bert_finetune.py --task evasion` 是九分类的版本，本报告没有用它（显存和时间不够，见下）。

## 结果

所有指标落在 `results/`：

| 文件 | 内容 |
| --- | --- |
| `metrics_*.json` | 每个模型 / 每个设置的准确率、宏平均 F1、类别级 P/R/F1、混淆矩阵 |
| `confusion_*.csv` | 混淆矩阵 |
| `pred_*.csv` | 逐条预测，便于复算 |
| `train_bert_clarity.log` | BERT 训练日志（每 100 步一行） |
| `summary_*.json` | 迁移、扩展实验的汇总 |

`figures/` 是报告里的图，`build_report.py` 直接读 `results/*.json` 生成表格，
报告里的数字不需要手抄。

## 硬件说明

实验机是一台 GTX 1650（4 GB）笔记本，bert-base 在 batch 8、长度 256 下实测每步约 1.0 秒，
一轮约 6.5 分钟。混合精度在这张卡上反而更慢（fp16 走不到 tensor core，实测 2.7 秒/步），
所以训练全程用 fp32。
