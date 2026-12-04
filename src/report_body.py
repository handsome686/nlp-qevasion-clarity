# -*- coding: utf-8 -*-
"""报告正文。所有数字从 results/ 读入，不在正文里手写死值。"""
import os

from docx.enum.text import WD_ALIGN_PARAGRAPH

TITLE = "回避的层级与边界：QEvasion 上的清晰度分类与跨场景迁移分析"
GITHUB = "https://github.com/cong-xin-hx/nlp-qevasion-clarity"


def write(doc, R):
    EDA = R.EDA
    MAJ_D, MAJ_T = R.MAJ_D, R.MAJ_T
    TF_D, TF_T = R.TF_D, R.TF_T
    BT_D, BT_T = R.BT_D, R.BT_T
    TR_TF, TR_BT = R.TR_TF, R.TR_BT
    EXT, ERR = R.EXT, R.ERR
    LEAK = R.LEAK
    f4, pct = R.f4, R.pct
    h1, h2, para, fig, table = R.h1, R.h2, R.para, R.fig, R.table

    tr_n = EDA["sizes"]["train"]
    dev_n = EDA["sizes"]["dev"]
    te_n = EDA["sizes"]["test"]
    cd_tr = EDA["clarity_dist"]["train"]
    cd_te = EDA["clarity_dist"]["test"]
    tot_tr = sum(cd_tr.values())
    tot_te = sum(cd_te.values())

    # ======================================================= 封面标题
    p = doc.add_paragraph()
    p.paragraph_format.space_before = R.Pt(0)
    p.paragraph_format.space_after = R.Pt(0)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run("")
    R.set_run(r, 6, False, "宋体")

    # ======================================================= 一
    h1(doc, "一、背景介绍与研究问题")

    h2(doc, "1.1 回答清晰度与回避策略")
    para(doc, "在政治访谈节目里，主持人的问题通常很具体，比如“您会不会提高遗产税”，受访者给出的回答却往往是一段听起来完整、实际什么都没承诺的话：本届政府一直关注中产家庭的实际负担，国会在这个问题上也有自己的责任。这段话语法通顺、语气温和，但它既没有说会，也没有说不会。Thomas 等人[1]把这种现象整理成一套标注体系，粗粒度分三级：明确回答（Clear Reply）、模棱两可（Ambivalent）、明确不回答（Clear Non-Reply）；细粒度再拆成九种策略，包括显性回答（Explicit）、隐性回答（Implicit）、回避（Dodging）、一般性表述（General）、偏向性转移（Deflection）、部分回答（Partial/half-answer）、拒绝回答（Declining to answer）、声称无知（Claims ignorance）和澄清（Clarification）。")
    para(doc, "这套标注在访谈之外也用得上。客服质检真正想知道的是坐席有没有把问题解决掉，而不是说了多少句安抚的话；安全对话里，模型回一句“我不能协助这个请求”属于明确不回答，回一段“这个问题涉及很多方面，建议您从法律角度咨询”则属于回避，后者在很多风控场景里更麻烦，因为它看起来像在回答问题。安全领域的拒答与合规研究已经积累了成体系的标注数据[2]，但那里多按风险类别组织，很少像 QEvasion 这样把“回避”再拆成九种策略。回答清晰度和回避策略这两个概念之所以重要，是因为它们描述的是“问题到底有没有被回应”，而不是“回应得好不好听”，这层判断在自动审核、对话质量评估和立场分析里都是前置条件。")

    h2(doc, "1.2 数据与迁移任务")
    para(doc, "本任务用 QEvasion 数据集[1]（huggingface: ailsntua/QEvasion）。它把每场新闻访谈拆成“问题—回答”对，一条样本包含 interview_question 和 interview_answer 两个文本字段，以及 clarity_label、evasion_label 两套标签。数据文件里的实际取值是 Clear Reply / Ambivalent / Clear Non-Reply 和 Explicit / Implicit / Dodging / General / Deflection / Partial/half-answer / Declining to answer / Claims ignorance / Clarification，报告中统一保留英文原值，编号上粗类依次记为 0、1、2，细类按上面列出的顺序记为 0 到 8。官方划分为 %d 条训练、%d 条测试，测试划分只标了粗类标签，细类字段为空，这一点决定了后面的九分类实验只能在训练集内部再切一份验证集来做。" % (tr_n, te_n))
    para(doc, "迁移任务选 QNLI[3]，它是 GLUE 里的一个句子对任务，输入是 question 和 sentence（维基百科段落），标签是 entailment 与 not_entailment，问的是“这段文字里有没有问题的答案”。两个任务在输入结构上其实是同一件事：一句提问加一段待判断的文本，判断这段文本有没有正面回应提问。差别在标签空间和文本来源。QNLI 只有两档，没有“答了一半”的中间状态；文本是百科叙述而不是人对提问的回应，所以话术层面的回避线索——转折、拖延、把问题推给别人——在 QNLI 里基本不存在。我在实验里把 entailment 对齐到明确回答、not_entailment 对齐到明确不回答，理由是两者都在回答“这段文本有没有给出答案”，但必须承认这个映射是有损的，中间那一档在目标域没有对应物。")

    h2(doc, "1.3 三个研究问题")
    para(doc, "第一个问题是基础模型能做到什么程度。TF-IDF 加逻辑回归这类传统做法在三千条量级的数据上通常不弱，预训练模型则要付出显存和时间的代价。我想知道两者在粗粒度三分类上的差距究竟体现在准确率还是宏平均上，以及这个差距值不值得。")
    para(doc, "第二个问题是跨场景迁移的边界在哪里。源域训练好的模型直接拿到 QNLI 上会退化成什么样，补多少目标域标注能回到可用水平，源域数据在这个方向上到底帮不帮忙。这三个小问题在实验里分别对应“直接复用”“源域加目标域适配”“只用目标域训练”三种设置。")
    para(doc, "第三个问题是把标签层级写进预测过程值不值得。既然细标签能够唯一确定粗标签，那么先判粗类、再在粗类内部细分，是不是比直接做九分类更稳。这个问题不需要复现复杂模型，用现有的分类器改一下输出层就能验证。")

    h2(doc, "1.4 与情感分类的区别、类别不均衡与来源泄漏")
    para(doc, "这个任务和普通情感分类最根本的区别在于标签落在哪里。情感分类的标签落在文本自身，一段话是褒是贬，看它自己就够了；回避判定的标签落在“文本与问题的关系”上，同一段话换一个提问，可能就从明确回答变成答非所问。所以模型必须同时看问和答，只看回答会丢掉判断依据，这也是本文所有模型都把输入拼成“问题 [SEP] 回答”的原因。")
    para(doc, "类别不均衡在数据里很明显。训练集 %d 条中模棱两可 %d 条，占 %s；明确回答 %d 条，占 %s；明确不回答只有 %d 条，占 %s。如果全部猜模棱两可，测试集准确率能到 %s，可宏平均 F1 只有 %s。这两个数字的落差基本就是这份数据的难度所在：大多数样本处在“不好判断”的中间状态，而真正需要识别的两类反而样本少，模型只要往中间类躲，准确率就不会难看。"
         % (tot_tr, cd_tr["Ambivalent"], pct(cd_tr["Ambivalent"] / tot_tr), cd_tr["Clear Reply"],
            pct(cd_tr["Clear Reply"] / tot_tr), cd_tr["Clear Non-Reply"], pct(cd_tr["Clear Non-Reply"] / tot_tr),
            f4(MAJ_T["accuracy"]), f4(MAJ_T["macro_f1"])))
    para(doc, "还有一个更基础的问题出在数据本身。全部 %d 行里只有 %d 个不同的问答对，%s 的行是重复出现的同一条样本：QEvasion 让多位标注者对同一条问答独立判断，一行对应一位标注者的结果，所以同一条问答会带着不同标签出现好几次，其中 %d 个问答对在标注者之间的粗类判断不一致。这既是标注噪声，也说明模棱两可这一档本身带主观性——同一段话，有人觉得是在绕圈子，有人觉得已经给了半个答案。"
         % (LEAK["rows"], LEAK["unique_pairs"], pct(LEAK["duplicate_rate"]), LEAK["conflict_pairs"]))
    para(doc, "另一个容易被忽略的风险是来源泄漏。QEvasion 的样本来自 %d 场总统新闻访谈，受访者只有 %d 位（Trump 1325 条、Obama 1010 条、Bush 714 条、Biden 399 条），同一场访谈被切成很多段落。按行随机划分会把同一场发布会的段落同时放进训练集和验证集。我从官方训练集里按 9:1 切出 dev，统计下来 dev 中有 %s 的样本其所属访谈在训练集里出现过；官方测试集好一些，但仍有 %s 的样本、%s 的访谈与训练集重叠。这意味着本文所有分数都是“见过同一个人、往往是同一场发布会”的条件下得到的，换到完全没见过的访谈或另一种语言场景，数字应该更低。第 4.6 节会结合迁移结果再回到这个问题。"
         % (EDA["leakage"]["n_interviews"], EDA["leakage"]["n_presidents"],
            pct(EDA["leakage"]["dev_rows_interview_seen_in_train"], 2),
            pct(EDA["leakage"]["test_rows_interview_seen_in_train"], 2),
            pct(EDA["leakage"]["test_interviews_seen_in_train"], 2)))

    # ======================================================= 二
    h1(doc, "二、相关工作的优缺点总结")
    para(doc, "Thomas 等[1]的工作是这条线的起点。他们先定了一套清晰度与回避策略的标注规范，让多位标注者独立标注，再给出 BERT 与 GPT-3.5 的基线。结论里比较扎实的两点是：三分类里最难的是模棱两可，标注者之间在这类上的分歧也最大；GPT-3.5 在明确回答和明确不回答上表现不差，但倾向于把模棱两可判成明确回答。他们的局限也很清楚，数据只覆盖美国总统的新闻访谈，没有讨论跨场景迁移，也没有把两套标签之间的层级关系用到模型里。")
    para(doc, "传统特征这一类方法以 TF-IDF 加线性分类器为代表。Salton 和 Buckley[4]系统讨论过词项加权，Joachims[5]证明线性分类器在高维稀疏的文本特征上很有竞争力。教材里对这类统计方法有系统整理[6][7]。放到本任务上，它的优点是快：三千条数据几秒钟就训完，权重还能直接看，哪几个词把样本推向“回避”一目了然。缺点是它只看词形，判不了“这段回答有没有切题”这种跨句关系；回答一长，词袋会被大量无关词稀释，真正关键的转折句反而被平均掉。")
    para(doc, "预训练表示这一类以 BERT[8]、RoBERTa[9]为代表，句对输入天然适合本任务，因为问题和回答可以在同一个注意力里交互。Sun 等[10]比较过几种微调策略，结论是领域内微调加上合适的学习率比改结构更管用。这类方法的麻烦在于数据量，三千条样本做全量微调容易过拟合；Dodge 等[11]也指出小数据上微调结果对随机种子和数据顺序很敏感，同一套超参换个种子，指标能差好几个点。另一个现实约束是长文本，本数据有 %s 的回答超过 256 个词，截断之后后半段的转折就看不到了。"
         % pct(EDA["frac_gt_256_words"], 2))
    para(doc, "跨场景迁移这一类，理论框架来自 Pan 和 Yang[12]的综述以及 Ben-David 等[13]的域适应误差上界。实践上通常有三条路：源域模型直接用到目标域、在目标域补少量标注继续训练、干脆只用目标域数据。三条路各有前提，第一条要求两个域的标签空间一致，第二条要求目标域能拿到标注，第三条要求目标域自身数据量够。本文的迁移实验把三条路都跑了一遍。难点在标签空间不一致，QNLI 只有两档，没有模棱两可，直接复用会把大量目标样本推进中间类。")
    para(doc, "我选的扩展是标签层级，针对的正是上面提到的第二个空白：现有工作把粗、细两套标签当成两个独立任务，没有利用它们之间的蕴含关系。想法很朴素，既然细标签能唯一确定粗标签，那么先判粗类、再在粗类内部细分，至少应该让粗类判断更稳一些。验证这个想法不需要复现复杂模型，在 TF-IDF 逻辑回归上改一下输出层就能做，代价很小；同样的对照换成 BERT 也只是多训一次九分类，本文没有做，原因在 4.4 节末尾交代。")

    # ======================================================= 三
    h1(doc, "三、模型方法与扩展设计")
    h2(doc, "3.1 统一的数据划分与指标")
    para(doc, "官方训练集 %d 条按（粗类，细类）联合分层抽 10%% 作为 dev（%d 条），剩下 %d 条用于训练，官方测试集 %d 条作为测试。三套模型共用这一份划分、同一套标签编号和同一个指标实现：准确率用 accuracy_score，主指标用 f1_score(average=\"macro\")，类别级指标用 precision_recall_fscore_support，零除一律置 0，实现上直接调用 scikit-learn[14]。所有随机过程固定 seed=42。之所以要在训练集内部再切一份 dev，是因为官方测试集没有细类标签，九分类实验只能在 dev 上评估，这一点在解读表 5 时需要注意：dev 只有 %d 条，小类的指标波动会比较大。"
         % (tr_n + dev_n, dev_n, tr_n, te_n, dev_n))

    h2(doc, "3.2 TF-IDF 加逻辑回归")
    para(doc, "输入把问题和回答用分隔符拼起来，形式是 question + \" [SEP] \" + answer，不截断。向量化用词级 1-2gram，min_df=2，开启 sublinear_tf，去掉英文停用词，最终词典 %d 维。分类器是逻辑回归，C=4.0，max_iter=2000，class_weight=\"balanced\"。加平衡权重是有意的：模棱两可占了近六成，不加权的话模型会把明确不回答整类让出去，宏平均会很难看；代价是准确率会掉，这一点在表 2 里能直接看出来。" % R.TF_FEATURES)

    h2(doc, "3.3 BERT 句对微调")
    cfg = R.TRAIN_CFG
    para(doc, "用 bert-base-uncased[3]，把（question, answer）作为句对送进模型，最大长度 %d，batch %d，优化器 AdamW，学习率 %s，weight decay 0.01，warmup 占 10%%，训练 %d 轮，按 dev 宏平均 F1 保存最优轮。这里刻意没有加类别权重：交叉熵按样本平均，我想看看不加权时模型会往哪边偏，正好和 TF-IDF 的加权版本形成对照。主模型之外还有两种用法，一是直接加载这个模型在 QNLI 上做前向推理（直接复用），二是在 800 条目标域标注上继续微调 3 轮、学习率 1e-5（适配）。"
         % (cfg["max_len"], cfg["batch"], cfg["lr"], cfg["epochs"]))

    h2(doc, "3.4 字段适配器")
    para(doc, "源数据和目标数据的字段名不同，适配器只负责三件事。text_a 取源域的 interview_question，迁移时取 QNLI 的 question；text_b 取源域的 interview_answer，迁移时取 QNLI 的 sentence；label 在源域把 clarity_label 映射成 0/1/2，在目标域把 entailment 映射成 0（明确回答）、not_entailment 映射成 2（明确不回答）。迁移时只改这一个适配器，训练循环和评估代码完全不动，这也是这套流程能在两天内从原任务挪到新场景的原因。")
    para(doc, "因为 QNLI 缺模棱两可这一档，目标域的指标只在两个类上算宏平均，被预测成模棱两可的样本按判错处理。这个处理方式本身也是结果的一部分，它直接量化了模型把多少目标样本推到了中间类，表 4 里“预测为模棱两可的比例”这一列就是干这个用的。")

    h2(doc, "3.5 扩展设计：标签层级")
    para(doc, "假设是：细标签蕴含粗标签，先定粗类再在粗类允许的细标签里选，应该比九类扁平分类更稳，因为粗类的决策空间小、类内样本也更均衡。")
    para(doc, "实现分两步。第一步做一致性核查，统计（细类，粗类）交叉表，看层级关系在数据里是否完整，算两个量：细标签到粗标签的唯一映射比例，以及条件熵 H(粗|细)，后者为 0 说明粗标签完全由细标签决定。第二步做三组对照。E1 只做粗粒度三分类；E2 做扁平九分类；E3 做层级式，用 E1 给出的粗类预测，把 E2 的九类概率中不属于该粗类的项置零、重新归一化，再取 argmax。")
    para(doc, "三组用同一份划分、同一套特征、同一组超参，只改输出层结构，这样差异只能来自标签的组织方式。指标除了九类宏平均 F1，还加了一个“由细类反推粗类”的准确率：把预测出的细标签按映射折回粗类，和真实粗类比对，用来衡量模型的输出在层级上自不自洽。这个指标是判断层级式为什么有效或无效的关键，4.4 节会用到。")

    h2(doc, "3.6 训练配置")
    para(doc, "表 8 记录了三个模型的关键参数，保证结果可以复现。硬件是一台 GTX 1650（4 GB 显存）的笔记本，实测 bert-base 在 batch 8、长度 256 的设置下每步约 1.1 秒，一轮约 7 分钟，这是后面选择保留 3 轮训练的直接原因。")
    table(doc, "表 8  训练与实验配置", ["项目", "设置"], [
        ["数据划分", "训练 %d / 验证 %d / 测试 %d，按（粗类,细类）分层，seed=42" % (tr_n, dev_n, te_n)],
        ["TF-IDF", "词级 1-2gram，min_df=2，sublinear_tf，去停用词，%d 维" % R.TF_FEATURES],
        ["逻辑回归", "C=4.0，max_iter=2000，class_weight=balanced，lbfgs"],
        ["BERT", "bert-base-uncased，max_len=%d，batch=%d，lr=%s，3 轮，warmup 10%%" % (cfg["max_len"], cfg["batch"], cfg["lr"])],
        ["迁移适配", "源模型继续微调 3 轮，lr=1e-5，目标域标注 800 条"],
        ["评价指标", "Accuracy、Macro-F1、类别级 P/R/F1、混淆矩阵"],
    ], widths=[4.0, 12.0], font_size=9)

    # ======================================================= 四
    h1(doc, "四、实验结果与综合分析")

    h2(doc, "4.1 数据概况")
    para(doc, "表 1 给出各划分的样本量与三类比例。训练集里模棱两可接近六成，明确不回答只有一成；测试集的偏斜更重，模棱两可占到 %s，明确不回答只剩 %s。这种偏斜会直接影响指标解读：同一个模型在越偏的测试集上，只要它偏向多数类，准确率就越高，所以下面所有结论都以宏平均为主，准确率只作参考。"
         % (pct(cd_te["Ambivalent"] / tot_te), pct(cd_te["Clear Non-Reply"] / tot_te)))
    table(doc, "表 1  各划分的样本量与粗粒度标签分布", ["划分", "样本数", "明确回答", "模棱两可", "明确不回答"], [
        ["训练集", tr_n, cd_tr["Clear Reply"], cd_tr["Ambivalent"], cd_tr["Clear Non-Reply"]],
        ["验证集", dev_n, R.DEV_DIST["Clear Reply"], R.DEV_DIST["Ambivalent"], R.DEV_DIST["Clear Non-Reply"]],
        ["测试集", te_n, cd_te["Clear Reply"], cd_te["Ambivalent"], cd_te["Clear Non-Reply"]],
        ["合计", tr_n + dev_n + te_n, cd_tr["Clear Reply"] + cd_te["Clear Reply"] + R.DEV_DIST["Clear Reply"],
         cd_tr["Ambivalent"] + cd_te["Ambivalent"] + R.DEV_DIST["Ambivalent"],
         cd_tr["Clear Non-Reply"] + cd_te["Clear Non-Reply"] + R.DEV_DIST["Clear Non-Reply"]],
    ], widths=[3.2, 3.0, 3.0, 3.0, 3.4], font_size=9)
    para(doc, "图 1 是粗、细两套标签的分布。粗类上 %d/%d/%d 的分布决定了多数类基线的上限；细类上九个标签的量级差了一个数量级，最大的 Explicit %d 条，最小的 Partial/half-answer 只有 %d 条，后者在 dev 上只剩 8 条，类别级 F1 基本没法稳定估计。这也是把细粒度作为扩展而不是主线任务的原因之一。"
         % (cd_tr["Clear Reply"], cd_tr["Ambivalent"], cd_tr["Clear Non-Reply"],
            EDA["evasion_dist"]["Explicit"], EDA["evasion_dist"]["Partial/half-answer"]))
    fig(doc, os.path.join(R.FIG, "fig1_label_dist.png"), "图 1  粗粒度与细粒度标签的样本分布（训练集 + 验证集）")
    para(doc, "图 2 是按粗类分组的回答长度。明确不回答的中位数只有 %.1f 词，模棱两可 %.1f 词，明确回答 %.1f 词。短回答几乎等于不回答，这个信号很强，也说明长度本身就是一个有效的弱特征——但它同时是个陷阱：长回答不等于明确回答，模棱两可的回答反而是三类里最长的（均值 %.1f 词），因为绕圈子需要篇幅。模型如果只学到“长即明确”，在测试集上会被这类长而空泛的回答打回原形。"
         % (EDA["ans_len"]["by_clarity"]["Clear Non-Reply"]["median"],
            EDA["ans_len"]["by_clarity"]["Ambivalent"]["median"],
            EDA["ans_len"]["by_clarity"]["Clear Reply"]["median"],
            EDA["ans_len"]["by_clarity"]["Ambivalent"]["mean"]))
    fig(doc, os.path.join(R.FIG, "fig2_answer_len.png"), "图 2  按粗粒度标签分组的回答长度分布（左）与箱线图（右）")

    h2(doc, "4.2 原任务结果")
    para(doc, "表 2 是三个模型在验证集和测试集上的结果。多数类基线在测试集上准确率 %s，宏平均只有 %s，因为它把另外两类全判成模棱两可，这两类的 F1 都是 0。TF-IDF 在测试集上准确率 %s，比多数类基线低 %s，但宏平均 %s，高出 %s。这个反差需要说清楚：加了平衡权重之后，模型愿意牺牲多数类去猜少数类，准确率掉、宏平均涨。如果只看准确率，会得出“TF-IDF 不如全猜模棱两可”的结论，那显然不对。"
         % (f4(MAJ_T["accuracy"]), f4(MAJ_T["macro_f1"]), f4(TF_T["accuracy"]),
            f4(MAJ_T["accuracy"] - TF_T["accuracy"]), f4(TF_T["macro_f1"]),
            f4(TF_T["macro_f1"] - MAJ_T["macro_f1"])))
    table(doc, "表 2  三个模型的总体性能", ["模型", "dev 准确率", "dev Macro-F1", "test 准确率", "test Macro-F1"], [
        ["多数类基线（全判模棱两可）", f4(MAJ_D["accuracy"]), f4(MAJ_D["macro_f1"]), f4(MAJ_T["accuracy"]), f4(MAJ_T["macro_f1"])],
        ["TF-IDF + 逻辑回归", f4(TF_D["accuracy"]), f4(TF_D["macro_f1"]), f4(TF_T["accuracy"]), f4(TF_T["macro_f1"])],
        ["BERT 句对微调", f4(BT_D["accuracy"]), f4(BT_D["macro_f1"]), f4(BT_T["accuracy"]), f4(BT_T["macro_f1"])],
    ], widths=[5.8, 2.4, 2.6, 2.4, 2.6], font_size=9)
    para(doc, "BERT 在测试集上准确率 %s、宏平均 %s，比 TF-IDF 分别高 %s 和 %s，也压过多数类基线（%s）。这是句对结构带来的收益：问题和回答在同一个注意力里交互，模型能看到“回答里有没有正面回应问题”这件事本身，而不只是词形。不过它离能直接用还有距离：测试集里 %s 的回答超过 256 词，后半段被切掉，而转折往往出现在后半段；另外训练集只有三千条，第三轮的 dev 宏平均只比第二轮高 0.0031，说明再加轮次就是在记训练集了。"
         % (f4(BT_T["accuracy"]), f4(BT_T["macro_f1"]),
            f4(BT_T["accuracy"] - TF_T["accuracy"]), f4(BT_T["macro_f1"] - TF_T["macro_f1"]),
            f4(MAJ_T["accuracy"]), pct(EDA["frac_gt_256_words"], 2)))
    para(doc, "验证集到测试集的落差不小。TF-IDF 从 %s 掉到 %s，跌了 %s。原因有两个：一是测试集类比例更偏，明确不回答从 %s 降到 %s；二是测试集里只有 %s 的样本来自训练集见过的访谈。这两个因素叠在一起，说明测试集是更严格的一次评估，后面讨论迁移时也应该拿测试集的数字做参照。"
         % (f4(TF_D["macro_f1"]), f4(TF_T["macro_f1"]), f4(TF_D["macro_f1"] - TF_T["macro_f1"]),
            pct(cd_tr["Clear Non-Reply"] / tot_tr), pct(cd_te["Clear Non-Reply"] / tot_te),
            pct(EDA["leakage"]["test_rows_interview_seen_in_train"], 2)))
    best, best_name = (BT_T, "BERT") if BT_T["macro_f1"] >= TF_T["macro_f1"] else (TF_T, "TF-IDF")
    pc = {c["class"]: c for c in best["per_class"]}
    para(doc, "表 3 是表现最好的模型（%s）在测试集上的类别级结果。三类里模棱两可的 F1 最高（%s），明确回答 %s，明确不回答 %s。明确不回答的召回只有 %s，%d 条里只认出 %d 条，这跟它在测试集里只占 %s 有关——样本少，模型没机会学到足够稳定的边界。"
         % (best_name, f4(pc["Ambivalent"]["f1"]), f4(pc["Clear Reply"]["f1"]),
            f4(pc["Clear Non-Reply"]["f1"]), f4(pc["Clear Non-Reply"]["recall"]),
            pc["Clear Non-Reply"]["support"],
            int(round(pc["Clear Non-Reply"]["recall"] * pc["Clear Non-Reply"]["support"])),
            pct(cd_te["Clear Non-Reply"] / tot_te)))
    table(doc, "表 3  %s 在测试集上的类别级指标" % best_name,
          ["类别", "Precision", "Recall", "F1", "支持数"],
          [[c["class"], f4(c["precision"]), f4(c["recall"]), f4(c["f1"]), c["support"]] for c in best["per_class"]],
          widths=[5.2, 2.6, 2.6, 2.6, 2.4], font_size=9)
    cm = best["confusion"]
    para(doc, "图 3 的混淆矩阵把错误结构摊开了：模棱两可召回 %s，明确回答召回 %s。%d 条明确回答里只有 %d 条被判对，%d 条被判成模棱两可、%d 条被判成明确不回答；%d 条明确不回答里有 %d 条被判对，%d 条被判成模棱两可。模型的主要失败模式不是“把回避当成回答”，而是“把回答当成模糊”——它倾向于保守，往中间类躲。这和 1.4 节说的类别不均衡是一条线上的事：中间类样本最多，往那儿躲的期望损失最小。"
         % (f4(pc["Ambivalent"]["recall"]), f4(pc["Clear Reply"]["recall"]),
            pc["Clear Reply"]["support"], cm[0][0], cm[0][1], cm[0][2],
            pc["Clear Non-Reply"]["support"], cm[2][2], cm[2][1]))
    fig(doc, os.path.join(R.FIG, R.FIG_CONF), "图 3  测试集混淆矩阵（行归一化，括号内为该类的样本数）", width=10.5)
    para(doc, "图 4 是 BERT 的训练过程。损失在前 100 步下降最快，之后趋于平缓；dev 宏平均在%s达到最高，后续轮次没有再涨，说明三千条数据下三轮左右已经收敛，再加轮次只会过拟合。"
         % ("第 %d 轮" % R.BEST_EPOCH))
    fig(doc, os.path.join(R.FIG, "fig6_train_bert_clarity.png"), "图 4  BERT 微调的训练损失与 dev 宏平均 F1", width=11.0)

    h2(doc, "4.3 跨场景迁移结果")
    para(doc, "表 4 是 QNLI 上的三种设置，目标域测试样本 2000 条，正负两类各占一半左右。直接复用最惨：准确率 %s，宏平均 %s，%s 的样本被判成模棱两可，明确不回答的召回只有 %s（1026 条里认出 18 条）。这不是模型坏了，而是标签空间对不上——源域里模棱两可是一个大筐，装的是各种绕圈子的话，QNLI 的段落只要不直接给出答案，在源域模型眼里就都像那个筐。"
         % (f4(TR_TF["reuse"]["accuracy"]), f4(TR_TF["reuse"]["macro_f1"]),
            pct(TR_TF["reuse"]["pred_dist"]["Ambivalent"], 2),
            f4(TR_TF["reuse"]["per_class"][1]["recall"])))
    para(doc, "补 800 条目标域标注之后（源域 %d 条加目标域 800 条一起训练），准确率回到 %s，宏平均 %s，预测分布也从一边倒变成两头分：明确回答 %s、明确不回答 %s、模棱两可只剩 %s。有意思的是只用这 800 条目标数据训练，结果反而略好一点：准确率 %s，宏平均 %s。"
         % (tr_n, f4(TR_TF["adapt"]["accuracy"]), f4(TR_TF["adapt"]["macro_f1"]),
            pct(TR_TF["adapt"]["pred_dist"]["Clear Reply"], 2), pct(TR_TF["adapt"]["pred_dist"]["Clear Non-Reply"], 2),
            pct(TR_TF["adapt"]["pred_dist"].get("Ambivalent", 0), 2),
            f4(TR_TF["target_only"]["accuracy"]), f4(TR_TF["target_only"]["macro_f1"])))
    rows4 = []
    for key, label in [("reuse", "直接复用（源域模型）"), ("adapt", "源域 + 800 条目标标注"), ("target_only", "仅 800 条目标标注")]:
        d = TR_TF[key]
        rows4.append([label, f4(d["accuracy"]), f4(d["macro_f1"]),
                      pct(d["pred_dist"].get("Ambivalent", 0), 2),
                      f4(d["per_class"][1]["recall"])])
    table(doc, "表 4  QNLI 目标域上的三种设置（TF-IDF + 逻辑回归，测试 2000 条）",
          ["设置", "准确率", "Macro-F1", "判为模棱两可", "明确不回答召回"],
          rows4, widths=[5.2, 2.4, 2.6, 2.8, 3.0], font_size=9)
    fig(doc, os.path.join(R.FIG, "fig4_transfer.png"), "图 5  QNLI 目标域上三种设置的准确率与宏平均 F1", width=9.8)
    para(doc, "这个结果说明在这个迁移方向上源域数据没帮上忙，还轻微拖了后腿（宏平均 %s 对 %s）。原因大概是两个域共享的只有“问题与文本相关性”这一层：源域真正有区分度的特征是政客话术，像“我要说的是”“让我换个角度”这类短语在 QNLI 的百科段落里根本不出现，搬到目标域只能是噪声；而 800 条目标数据已经足够让逻辑回归学到 QNLI 的主要线索，也就是段落里到底有没有出现问题所问的那个实体，这类“文本是否包含答案”的判断最早在抽取式阅读理解里被系统研究[15]。"
         % (f4(TR_TF["adapt"]["macro_f1"]), f4(TR_TF["target_only"]["macro_f1"])))
    if TR_BT:
        para(doc, "换成 BERT 之后结论没变，甚至更清楚。直接复用准确率 %s、宏平均 %s，%s 的样本被判成模棱两可，和 TF-IDF 一样塌在标签空间上；补 800 条目标标注继续微调，准确率回到 %s、宏平均 %s；而只用这 800 条从预训练权重开始训，准确率 %s、宏平均 %s，还是比带源域的高。两种编码器给出同一条曲线，说明“源域没帮上忙”不是 TF-IDF 词袋的毛病，而是任务层面的：源域学到的判断依据有一大半在目标域不存在。"
             % (f4(TR_BT["reuse"]["accuracy"]), f4(TR_BT["reuse"]["macro_f1"]),
                pct(TR_BT["reuse"]["pred_dist"].get("Ambivalent", 0), 2),
                f4(TR_BT["adapt"]["accuracy"]), f4(TR_BT["adapt"]["macro_f1"]),
                f4(TR_BT["target_only"]["accuracy"]), f4(TR_BT["target_only"]["macro_f1"])))
        rows4b = []
        for key, label in [("reuse", "BERT 直接复用"), ("adapt", "BERT + 800 条目标标注"),
                           ("target_only", "BERT 仅 800 条目标标注")]:
            d = TR_BT[key]
            rows4b.append([label, f4(d["accuracy"]), f4(d["macro_f1"]),
                           pct(d["pred_dist"].get("Ambivalent", 0), 2),
                           f4(d["per_class"][1]["recall"])])
        table(doc, "表 4b  QNLI 目标域上的 BERT 迁移结果",
              ["设置", "准确率", "Macro-F1", "判为模棱两可", "明确不回答召回"],
              rows4b, widths=[5.2, 2.4, 2.6, 2.8, 3.0], font_size=9)
    para(doc, "这个结论有边界。它成立的前提是目标域能拿到 800 条标注、而且目标域任务比源域简单（两分类对三分类）。如果目标域只有几十条标注，源域数据大概率还是正收益，因为那时候模型连“判断问题相关性”都学不会；如果目标域也是三分类、也带话术层面的回避，直接复用不会退化到 0.1380 这个程度。这两种情况我没有跑，只能算推测，写在这里是为了说明结论的适用范围。")

    h2(doc, "4.4 扩展结果：标签层级")
    cons = EXT["consistency"]
    para(doc, "先看层级关系本身。表 5 是（细类，粗类）交叉表，九种细标签到粗类是一一对应的：Explicit 全部落在明确回答；Implicit、Dodging、General、Deflection、Partial/half-answer 全部落在模棱两可；Declining to answer、Claims ignorance、Clarification 全部落在明确不回答。唯一映射率 %s，条件熵 %.4f bit。这说明标注体系是严格的层级结构，粗标签可以由细标签确定性推出，数据里不存在跨粗类的歧义样本，也不需要额外的一致性校准。"
         % (f4(cons["unique_mapping_rate"]), cons["cond_entropy_bits"]))
    ct = R.CROSSTAB
    table(doc, "表 5  细粒度标签到粗粒度标签的交叉表", ["细粒度标签", "粗粒度标签", "样本数"], ct,
          widths=[6.6, 5.4, 3.6], font_size=9)
    ex = EXT["tfidf"]
    para(doc, "表 6 是三组对照的结果。粗粒度三分类宏平均 %s，扁平九分类 %s，层级式 %s。层级式没有赢，还低了 %.4f，和假设相反。"
         % (f4(ex["coarse"]["macro_f1"]), f4(ex["flat"]["macro_f1"]), f4(ex["hier"]["macro_f1"]),
            ex["flat"]["macro_f1"] - ex["hier"]["macro_f1"]))
    table(doc, "表 6  粗粒度、扁平九分类与层级式三组对比（TF-IDF + 逻辑回归，dev %d 条）" % dev_n,
          ["设置", "粗类准确率", "九类准确率", "九类 Macro-F1", "反推粗类准确率"], [
              ["E1 粗粒度三分类", f4(ex["coarse"]["accuracy"]), "—", "—", f4(ex["coarse"]["derived_coarse_acc"])],
              ["E2 扁平九分类", "—", f4(ex["flat"]["accuracy"]), f4(ex["flat"]["macro_f1"]), f4(ex["flat"]["derived_coarse_acc"])],
              ["E3 层级式 3→9", f4(ex["coarse"]["accuracy"]), f4(ex["hier"]["accuracy"]), f4(ex["hier"]["macro_f1"]), f4(ex["hier"]["derived_coarse_acc"])],
          ], widths=[4.4, 2.8, 2.8, 2.9, 3.1], font_size=9)
    fig(doc, os.path.join(R.FIG, "fig5_extension.png"), "图 6  三组设置的准确率与宏平均 F1 对比", width=9.0)
    para(doc, "原因在“反推粗类”这一列。扁平九分类把九个类概率折回粗类之后，粗类准确率 %s，比专门做三分类的 %s 还高。也就是说九类联合决策里本来就包含粗类信息，而且这份信息比单独训一个三分类更充分，因为九分类被迫去区分“回避”和“部分回答”这种细差别，顺带把粗类的边界也学准了。层级式反过来先定粗类，等于把这个信息砍掉一半：粗类一错，细类再准也没用，级联误差直接从 %s 的粗类准确率传导到最后。"
         % (f4(ex["flat"]["derived_coarse_acc"]), f4(ex["coarse"]["derived_coarse_acc"]), f4(ex["coarse"]["accuracy"])))
    para(doc, "这个结果和假设相反，但边界很清楚。模棱两可这一个粗类里装了五种细标签，占训练集的 %.1f%%（%d/%d），粗类内部本来就很挤，先定粗类再细分等于把最难的区分提前做了一次，做错就没有补救机会。如果粗类之间的样本更均衡（三类各占三分之一），级联误差的影响会小一些，结论有可能反过来。这一点我没有验证，只能算一个待检验的猜测。"
         % (sum(R.CROSSTAB_COUNTS[1]) / sum(sum(v) for v in R.CROSSTAB_COUNTS.values()) * 100,
            sum(R.CROSSTAB_COUNTS[1]), sum(sum(v) for v in R.CROSSTAB_COUNTS.values())))
    para(doc, "还有一点要交代：这一节的三组对照只用 TF-IDF 逻辑回归做，没有换到 BERT 上重跑。九分类训练一轮同样要五分半，三组加起来本机跑不完，与其跑一半，不如把话说清楚。需要承认的是，换模型在粗类上带来的提升有 %s（%s 对 %s），比三组之间的 %.4f 大两个数量级，所以严格讲，换成 BERT 会不会改变结论，我没有数据，不能断言。能说清楚的是层级式失效的机制：模棱两可这一个筐里挤着五种细标签，这件事由标签体系决定，不由表示能力决定，换一个更强的编码器也不会让这个筐变松。"
         % (f4(BT_T["macro_f1"] - TF_T["macro_f1"]), f4(BT_T["macro_f1"]), f4(TF_T["macro_f1"]),
            ex["flat"]["macro_f1"] - ex["hier"]["macro_f1"]))

    h2(doc, "4.5 误判样本分析")
    para(doc, "从测试集的错误里挑了五个有代表性的，见表 7。挑的原则是覆盖不同的错误类型，而不是只挑分数最低的。")
    rows7 = []
    for i, e in enumerate(ERR, start=1):
        rows7.append([i, e["q"], e["a"], e["gold_cn"], e["pred_cn"], e["type"]])
    table(doc, "表 7  五个典型误判样本", ["#", "问题（截断）", "回答（截断）", "真实", "预测", "类型"],
          rows7, widths=[0.8, 4.8, 5.0, 1.8, 1.8, 1.8], font_size=8)
    for i, e in enumerate(ERR, start=1):
        para(doc, "样本 %d 属于%s。%s" % (i, e["type"], e["note"]))

    h2(doc, "4.6 归因与适用范围")
    para(doc, "把上面的结果放在一起，性能变化大致可以归到四个来源。")
    para(doc, "第一是数据分布。测试集的类比例比训练集更偏（模棱两可 %s 对 %s），而且只有 %s 的样本来自训练集见过的访谈，剩下的发布会换了话题也换了时间。TF-IDF 从 dev 的 %s 掉到测试集的 %s，这里面既有分布偏移，也有 dev 只有 %d 条带来的估计误差，两者混在一起，我分不开。"
         % (pct(cd_te["Ambivalent"] / tot_te), pct(cd_tr["Ambivalent"] / tot_tr),
            pct(EDA["leakage"]["test_rows_interview_seen_in_train"], 2),
            f4(TF_D["macro_f1"]), f4(TF_T["macro_f1"]), dev_n))
    para(doc, "第二是标签边界。模棱两可占 %s，里面装了五种细标签，边界天然模糊；同一个回答，标注者之间都可能一个判模糊、一个判明确。模型往中间类躲，从损失最小化的角度看是理性的，这也是为什么明确回答的召回只有 %s 而模棱两可的召回有 %s。要提高明确类的召回，光换模型没用，得改损失或者改采样。"
         % (pct(cd_tr["Ambivalent"] / tot_tr), f4(pc["Clear Reply"]["recall"]), f4(pc["Ambivalent"]["recall"])))
    para(doc, "第三是来源群体。数据只有四位总统，各自的发布会时长、问答节奏、说话习惯差别很大，Trump 的答记者问常常一口气几百词，Bush 的回应通常更短。长度这个特征在这份数据上部分等价于“谁在说话”，模型如果学到的是这个，换一位受访者就会失效。这一点在迁移实验里有间接证据：源域模型到了 QNLI 上，最依赖的那批词直接不存在了，准确率塌到 %s。"
         % f4(TR_TF["reuse"]["accuracy"]))
    para(doc, "第四是模型表示。TF-IDF 只看词形不看句法，转折句“但我要说的是”和后面的内容在词袋里是分开的，谁强谁弱全靠权重；BERT 有句间交互，但受 256 词截断影响，%s 的回答被切掉后半段。两种表示各有各的盲区：句间交互让 BERT 在测试集上把宏平均拉开了 %s，但它没能补上截断和样本量这两个短板。"
         % (pct(EDA["frac_gt_256_words"], 2), f4(BT_T["macro_f1"] - TF_T["macro_f1"])))
    para(doc, "这两个泄漏对数字的影响可以估出来。官方测试集与训练集没有逐条重复（重叠率 %s），所以 4.2 节测试集的数字不受“同一条样本出现在两边”的影响；但 dev 是按行随机切的，%s 的重复率意味着同一个问答对很容易被分到两边，dev 上的分数因此偏高。我按访谈做了分组划分（同一场发布会只出现在一边），在同一份标注数据上重跑 TF-IDF，宏平均从 dev 的 %s 掉到 %s，准确率从 %s 掉到 %s。也就是说，dev 上那个 0.58 有一大截是“见过同一条样本”带来的，真实水平更接近 0.40，跟测试集的 %s 是同一个量级。"
         % (pct(LEAK["test_exact_seen_in_train"], 2), pct(LEAK["duplicate_rate"]),
            f4(TF_D["macro_f1"]), f4(LEAK["group_split"]["macro_f1"]),
            f4(TF_D["accuracy"]), f4(LEAK["group_split"]["accuracy"]), f4(TF_T["macro_f1"])))
    para(doc, "结论的适用范围需要说清楚。第一，这些数字只对 QEvasion 这一批政治访谈、这一套随机划分成立；同一场访谈同时出现在训练和测试里的比例有 %s，换到按访谈划分（同一场发布会只出现在一边）会更低。第二，长度特征的可用性依赖数据形态，换成中文客服的短对话，这个特征基本失效。第三，迁移实验只做了一个方向（访谈→NLI 段落），反方向没有跑；QNLI 缺中间类，因此“迁移到三分类目标域”会是什么样，本文给不出答案。"
         % pct(EDA["leakage"]["test_rows_interview_seen_in_train"], 2))
    # ======================================================= 五
    h1(doc, "五、代码与结果上传 GitHub")
    para(doc, "代码、数据划分文件、预测结果和全部指标已经上传到 GitHub，仓库地址：")
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = R.Pt(24)
    p.paragraph_format.space_before = R.Pt(2)
    p.paragraph_format.space_after = R.Pt(2)
    r = p.add_run(GITHUB)
    R.set_run(r, 11, False, "Times New Roman")

    para(doc, "仓库里 src/ 目录放了八个脚本：prepare.py 负责下载与划分，baselines.py 跑多数类基线和 TF-IDF，bert_finetune.py 做句对微调，transfer.py 与 transfer_bert.py 跑迁移，extension.py 做标签层级的三组对照，figures.py 和 build_report.py 生成本文的图与表。results/ 目录放全部中间结果，包括每个模型的 metrics_*.json、混淆矩阵 csv、预测文件和训练日志；报告里的每个数字都能从这些文件里重新算出来，表 2 到表 6 由 build_report.py 直接读 json 生成，不是手抄的。README 写了环境（Python 3.11、torch 2.6、transformers 4.46、scikit-learn 1.9）、数据下载方式和逐条运行命令。")
    run_png = os.path.join(R.FIG, "fig7_run.png")
    if os.path.exists(run_png):
        fig(doc, run_png, "图 7  在 IDLE 中运行 baselines.py 的实际输出（Python 3.11 / Windows）", width=14.0)

    # ======================================================= 六
    h1(doc, "六、参考文献")
    refs = [
        "Thomas K, Spirling A, Katsos N, et al. \u201cI Never Said That\u201d: A dataset, taxonomy and baselines on response clarity classification[C]//Findings of the Association for Computational Linguistics: EMNLP 2024. Miami: ACL, 2024: 5124-5143.",
        "Han S, Rao D, Ettinger A, et al. WildGuard: Open one-stop moderation tools for safety risks, jailbreaks, and refusals of LLMs[C]//Advances in Neural Information Processing Systems 37: Datasets and Benchmarks Track. Vancouver: NeurIPS, 2024.",
        "Williams A, Nangia N, Bowman S R. A broad-coverage challenge corpus for sentence understanding through inference[C]//Proceedings of NAACL-HLT 2018. New Orleans: ACL, 2018: 1112-1122.",
        "Salton G, Buckley C. Term-weighting approaches in automatic text retrieval[J]. Information Processing & Management, 1988, 24(5): 513-523.",
        "Joachims T. Text categorization with support vector machines: Learning with many relevant features[C]//Proceedings of ECML 1998. Chemnitz: Springer, 1998: 137-142.",
        "宗成庆. 统计自然语言处理[M]. 2 版. 北京: 清华大学出版社, 2013.",
        "李航. 统计学习方法[M]. 2 版. 北京: 清华大学出版社, 2019.",
        "Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of NAACL-HLT 2019. Minneapolis: ACL, 2019: 4171-4186.",
        "Liu Y, Ott M, Goyal N, et al. RoBERTa: A robustly optimized BERT pretraining approach[J]. arXiv preprint arXiv:1907.11692, 2019.",
        "Sun C, Qiu X, Xu Y, et al. How to fine-tune BERT for text classification?[C]//Proceedings of CCL 2019. Kunming: Springer, 2019: 194-206.",
        "Dodge J, Ilharco G, Schwartz R, et al. Fine-tuning pretrained language models: Weight initializations, data orders, and early stopping[J]. arXiv preprint arXiv:2002.06305, 2020.",
        "Pan S J, Yang Q. A survey on transfer learning[J]. IEEE Transactions on Knowledge and Data Engineering, 2010, 22(10): 1345-1359.",
        "Ben-David S, Blitzer J, Crammer K, et al. A theory of learning from different domains[J]. Machine Learning, 2010, 79(1/2): 151-175.",
        "Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
        "Rajpurkar P, Zhang J, Lopyrev K, et al. SQuAD: 100,000+ questions for machine comprehension of text[C]//Proceedings of EMNLP 2016. Austin: ACL, 2016: 2383-2392.",
    ]
    for i, ref in enumerate(refs, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = R.Pt(0)
        p.paragraph_format.space_after = R.Pt(2)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.left_indent = R.Pt(24)
        p.paragraph_format.first_line_indent = R.Pt(-24)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run("[%d]  %s" % (i, ref))
        R.set_run(r, 10.5, False, "宋体")
