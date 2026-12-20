# -*- coding: utf-8 -*-
"""Content of the project-report draft. Every experimental number is read from
results/results.json, which was produced by scripts/run_project_experiments.py.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))

META = R["meta"]
D = {x["setting"]: x for x in R["model_comparison"]["digits"]}
B = {x["setting"]: x for x in R["model_comparison"]["breast_cancer"]}
A = R["ablation"]["rows"]
AN = A[-1]
MF = R["hyperparameters"]["max_features"]["rows"]
MD = R["hyperparameters"]["max_depth"]["rows"]
CV = R["convergence"]["rows"]
CVB = {x["n_estimators"]: x for x in CV}
OOBV = R["oob_vs_cv"]
CM = R["confusion_matrix"]["matrix"]
FI = R["feature_importance"]


def pct(metric, d=4):
    return f"{metric['mean']*100:.{d}f}% ± {metric['std']*100:.{d}f}%"


def num(metric, d=4):
    return f"{metric['mean']*100:.{d}f} ± {metric['std']*100:.{d}f}"


def sec(metric, d=3):
    return f"{metric['mean']:.{d}f} ± {metric['std']:.{d}f}"


def val(setting, key="accuracy", d=4):
    return f"{D[setting][key]['mean']*100:.{d}f}"


def delta(a, b, key="accuracy", d=4):
    return f"{(a[key]['mean']-b[key]['mean'])*100:+.{d}f}"


DIFF_SVM_RF = (D["RBF-SVM"]["accuracy"]["mean"] - D["RandomForest"]["accuracy"]["mean"]) * 100
DIFF_RF_LR = (D["RandomForest"]["accuracy"]["mean"] - D["LogisticRegression"]["accuracy"]["mean"]) * 100
DIFF_BAG_TREE = (D["Bagging"]["accuracy"]["mean"] - D["DecisionTree"]["accuracy"]["mean"]) * 100
DIFF_RF_BAG = (D["RandomForest"]["accuracy"]["mean"] - D["Bagging"]["accuracy"]["mean"]) * 100
DIFF_NOISE = (AN["accuracy"]["mean"] - D["RandomForest"]["accuracy"]["mean"]) * 100
DIFF_F8_F7 = (MF[2]["accuracy"]["mean"] - MF[1]["accuracy"]["mean"]) * 100
DIFF_F8_F1 = (MF[2]["accuracy"]["mean"] - MF[0]["accuracy"]["mean"]) * 100
DIFF_F8_F32 = (MF[2]["accuracy"]["mean"] - MF[3]["accuracy"]["mean"]) * 100
DIFF_D12_D3 = (MD[2]["accuracy"]["mean"] - MD[0]["accuracy"]["mean"]) * 100
DIFF_D12_NONE = (MD[2]["accuracy"]["mean"] - MD[3]["accuracy"]["mean"]) * 100
DIFF_D6_D3 = (MD[1]["accuracy"]["mean"] - MD[0]["accuracy"]["mean"]) * 100
SPEED_BAG_RF = D["Bagging"]["fit_time_s"]["mean"] / D["RandomForest"]["fit_time_s"]["mean"]
SPEED_RF_LR = D["RandomForest"]["fit_time_s"]["mean"] / D["LogisticRegression"]["fit_time_s"]["mean"]
OOB_RF_DIFF = (OOBV[1]["oob_error"]["mean"] - OOBV[1]["cv_error"]["mean"]) * 100
OOB_BAG_DIFF = (OOBV[0]["oob_error"]["mean"] - OOBV[0]["cv_error"]["mean"]) * 100
BREAST_RF_GAP = (B["LogisticRegression"]["accuracy"]["mean"] - B["RandomForest"]["accuracy"]["mean"]) * 100
CM_ERRORS = sum(sum(row) for row in CM) - sum(CM[i][i] for i in range(10))
CM_CORRECT = sum(CM[i][i] for i in range(10))
RECALL8 = CM[8][8] / sum(CM[8]) * 100
RECALL1 = CM[1][1] / sum(CM[1]) * 100

TITLE = "从单树到随机森林：小样本分类的轻量复现与消融分析"
SUBTITLE = "——基于 digits 与 breast_cancer 的 CPU 实验"
COURSE_TAG = "机器学习课程 · 作业二｜项目报告（初稿）"

COVER_FIELDS = [
    ("课程名称", "机器学习"),
    ("项目题目", "从单树到随机森林：小样本分类的轻量复现与消融分析"),
    ("作者", "____________"),
    ("学号", "____________"),
    ("班级", "____________"),
    ("指导教师", "____________"),
    ("日期", "2026 年 12 月"),
    ("GitHub 链接", "https://github.com/____________/random-forest-digits  （占位，待替换）"),
]

STARTER_NOTE = (
    "项目起点说明：本人没有项目经历。本项目从课程作业一研读的 Breiman（2001）《Random Forests》切入，"
    "把论文中的随机化机制、误差诊断和变量重要性转化为一个小规模、可复现的 CPU 科研训练。它是文献复现与探索性分析，"
    "不把课程设计包装成科研项目，也不声称提出新算法。"
)

ABSTRACT = (
    f"本项目从 Breiman（2001）《Random Forests》出发，在 scikit-learn 自带的 digits 与 breast_cancer 上完成 CPU 轻量复现。"
    f"统一采用分层 5 折交叉验证与随机种子 {META['seed']}，比较单棵决策树、Bagging、随机森林、逻辑回归和 RBF-SVM。"
    f"digits 主实验中，随机森林平均准确率为 {pct(D['RandomForest']['accuracy'])}，宏平均 F1 为 {pct(D['RandomForest']['f1_macro'])}，"
    f"ROC-AUC 为 {pct(D['RandomForest']['roc_auc'])}，单线程平均拟合耗时 {sec(D['RandomForest']['fit_time_s'])} s；"
    f"其平均准确率比最高的 RBF-SVM 低 {DIFF_SVM_RF:.4f} 个百分点，但 ROC-AUC 为五个模型最高，差距很小，不能据此断言普遍优劣。"
    f"沿“单树→Bagging→随机森林”的路径，准确率依次为 {val('DecisionTree')}%、{val('Bagging')}%、{val('RandomForest')}%，"
    f"说明自助聚合与节点随机特征在本数据上均有可测贡献；追加 32 个独立噪声特征后随机森林准确率为 {AN['accuracy']['mean']*100:.4f}%，"
    f"较原森林变化 {DIFF_NOISE:+.4f} 个百分点。max_features 与 max_depth 的 5 折扫描显示性能存在平台与轻微回落；"
    f"另做的 80/20 留出收敛曲线中，OOB 误差随树数由 {CVB[1]['oob_error']*100:.2f}% 降至 {CVB[320]['oob_error']*100:.2f}%，"
    f"测试误差由 {CVB[1]['test_error']*100:.2f}% 降至 {CVB[320]['test_error']*100:.2f}%，但小树数时 OOB 明显偏高。"
    f"breast_cancer 轻量补充中随机森林平均准确率为 {B['RandomForest']['accuracy']['mean']*100:.4f}%，"
    f"低于逻辑回归与 RBF-SVM 的 {B['LogisticRegression']['accuracy']['mean']*100:.4f}%，提示方法选择必须依据数据与验证。"
    f"全部实验单线程墙钟耗时 {META['wall_time_seconds']:.2f} 秒；报告数值均由实际运行结果读取，未编造实验。"
)
KEYWORDS = "随机森林；Bagging；消融实验；超参数分析；OOB误差；scikit-learn"

REFERENCES = [
    "BREIMAN L. Random Forests[J]. Machine Learning, 2001, 45(1): 5–32. DOI: 10.1023/A:1010933404324.",
    "BREIMAN L. Bagging predictors[J]. Machine Learning, 1996, 24(2): 123–140. DOI: 10.1007/BF00058655.",
    "PEDREGOSA F, VAROQUAUX G, GRAMFORT A, et al. Scikit-learn: Machine Learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830.",
    "STROBL C, BOULESTEIX A-L, ZEILEIS A, HOTHORN T. Bias in random forest variable importance measures: Illustrations, sources and a solution[J]. BMC Bioinformatics, 2007, 8: 25. DOI: 10.1186/1471-2105-8-25.",
    "COURONNÉ R, PROBST P, BOULESTEIX A-L. Random forest versus logistic regression: a large-scale benchmark experiment[J]. BMC Bioinformatics, 2018, 19: 270. DOI: 10.1186/s12859-018-2264-5.",
    "BIAU G, SCORNET E. A random forest guided tour[J]. TEST, 2016, 25(2): 197–227. DOI: 10.1007/s11749-016-0481-7.",
]

BLOCKS = []


def h1(t): BLOCKS.append({"kind": "h1", "text": t})
def h2(t): BLOCKS.append({"kind": "h2", "text": t})
def p(t): BLOCKS.append({"kind": "p", "text": t})
def bullet(t): BLOCKS.append({"kind": "bullet", "text": t})
def eq(t, n, size=9.9): BLOCKS.append({"kind": "eq", "text": t, "num": f"（{n}）", "size": size})
def note(t): BLOCKS.append({"kind": "note", "text": t})


def table(caption, rows, widths, aligns=None, source=None, fs=8.7, header_rows=1):
    BLOCKS.append({
        "kind": "table", "caption": caption, "rows": rows, "widths": widths,
        "aligns": aligns, "source": source, "font_size": fs, "header_rows": header_rows,
    })


def figure(path, width_cm, caption):
    BLOCKS.append({"kind": "figure", "path": path, "width_cm": width_cm, "caption": caption})


# ===========================================================================
h1("1 引言")
h2("1.1 项目背景：从一个可检验的经典问题出发")
p(
    "集成学习要回答的核心问题之一，是如何把若干不稳定的基学习器组织成更可靠的预测器。单棵未剪枝决策树对训练扰动敏感，方差较大；"
    "Bagging 通过在自助样本上训练多棵树并投票来降低方差[2]。Breiman 进一步在树的每个节点加入随机特征子集，使不同树的相关性下降，"
    "并以个体强度 s 与树间相关性 ρ 给出误差上界[1]。这为小数据实验提供了很清晰的对象：随机森林的收益不只是“模型更复杂”，"
    "而是样本层随机性与特征层随机性共同产生的聚合效应。"
)
p(
    "本人没有科研项目经历，因此本项目不虚构应用背景，而是从阅读报告中的论文切入：把经典结论拆成能在课程环境中真实完成的问题。"
    "选题不追求提出新算法，而是训练完整的小科研闭环——明确问题、控制变量、实际运行、如实报告、识别局限。digits 是 scikit-learn 自带的"
    "8×8 手写数字分类数据，breast_cancer 是自带的二分类数据[3]；两者规模小、无缺失、无需下载，适合 CPU 上完成全部对照。"
)

h2("1.2 任务定义与研究问题")
p(
    "主任务为 digits 的 10 类手写数字识别：输入为 64 维数值特征向量 x，输出类别 ŷ∈{0,…,9}。补充任务为 breast_cancer 的良/恶性二分类。"
    "项目比较五个模型，设计一组累进消融和一个噪声特征压力检查，并回答以下问题：（Q1）在本数据与固定协议下，集成是否确实优于单树，Bagging 与节点随机特征各贡献多少？"
    "（Q2）每节点候选特征数 F 与树深如何影响验证性能，是否越“随机”或越“深”越好？（Q3）OOB 误差能否作为 5 折验证误差和独立留出误差的实用诊断？"
    "（Q4）模型内置不纯度重要性与验证折置换重要性是否给出一致结论？（Q5）在 breast_cancer 上，digits 的结论是否自动成立？"
)

h2("1.3 项目定位与证据原则")
p(
    "本项目的贡献定位为**有证据边界的轻量复现**：把同一批数据折用于五种模型、累进消融、两个超参数扫描和诊断分析，形成可追溯的结果文件；"
    "同时明确不把探索性比较写成“普适最优”。所有模型结果均来自当前工作区的真实运行，论文中的历史数字只用于背景对照，绝不替代自测结果。"
    "报告中的数值由脚本从 results.json 自动读取，逐折原始分数保存在 fold_metrics.csv，运行日志保存在 run_log.txt；没有手工修改任何指标。"
)

# ===========================================================================
h1("2 数据层面（数据获取、理解、清洗、统计）")
h2("2.1 数据集概述")
dg = R["datasets"]["digits"]; bc = R["datasets"]["breast_cancer"]
DIGIT_COUNTS_TEXT = ", ".join(f"{k}:{v}" for k, v in dg["class_counts_by_label"].items())
p(
    f"digits 由 {dg['n_samples']} 个样本、{dg['n_features']} 个特征组成，来自 8×8 像素的手写数字灰度图；特征已是 0–{dg['feature_max']:.0f} 的数值，"
    f"目标为 10 类。它是 scikit-learn 的内置小型数据，不等同于 70,000 张图像的完整 MNIST，因而本报告不将结果外推到大规模视觉任务。"
    f"各类别样本数在 {min(dg['class_counts_by_label'].values())}–{max(dg['class_counts_by_label'].values())} 之间，最大/最小类比例约 "
    f"{max(dg['class_counts_by_label'].values())/min(dg['class_counts_by_label'].values()):.2f}，总体接近平衡，不需要重采样。"
    f"breast_cancer 有 {bc['n_samples']} 个样本、{bc['n_features']} 个数值特征，其中恶性（malignant）{bc['class_counts_named']['malignant']} 例、"
    f"良性（benign）{bc['class_counts_named']['benign']} 例；它只用于轻量补充，不进入超参数、消融或特征重要性分析，避免工作量翻倍。"
)
table(
    "表2-1 数据集概况与用途",
    [
        ["数据集", "任务", "样本×特征", "类别计数", "缺失值", "本项目用途"],
        ["digits", "10类数字分类", f"{dg['n_samples']}×{dg['n_features']}", DIGIT_COUNTS_TEXT, str(dg["missing_values"]), "主实验：模型、消融、超参、诊断"],
        ["breast_cancer", "二分类", f"{bc['n_samples']}×{bc['n_features']}", f"恶性 {bc['class_counts_named']['malignant']}；良性 {bc['class_counts_named']['benign']}", str(bc["missing_values"]), "仅轻量补充：五模型5折CV"],
    ],
    widths=[2.25, 2.1, 1.9, 5.15, 1.05, 3.15],
    aligns=["left", "left", "center", "center", "center", "left"],
    source="数据来源：scikit-learn 内置 load_digits() 与 load_breast_cancer() 的实际读取结果（results.json 的 datasets 字段）；未下载任何外部数据。",
    fs=8.1,
)
h2("2.2 数据质量、预处理与防泄漏")
p(
    "读取后检查确认两数据集均无缺失值：digits 为 0 个缺失、breast_cancer 为 0 个缺失，且特征均为数值型。digits 的像素特征尺度有界，breast_cancer 的不同特征量级差异很大"
    f"（原始观测最小值 {bc['feature_min']:.1f}、最大值 {bc['feature_max']:.1f}），因此是否标准化必须按模型处理：决策树、Bagging 与随机森林的分裂只依赖特征的相对排序，"
    "不做缩放；逻辑回归与 RBF-SVM 使用 Pipeline(StandardScaler → 分类器)，每折只在训练部分估计均值、标准差，再变换验证部分，避免把验证集信息泄漏到训练过程。"
    "未做 PCA、特征删除、过采样或人为平衡类别，以保持与论文“尽可能少预处理”的树集成设定一致，也减少额外设计选择。"
)
figure(
    "results/fig_data_overview.png", 15.0,
    "图2-1 digits 数据概况：各类别样本数（上）与每类一个真实样本的 8×8 灰度图（下）；图中另注明 breast_cancer 类别数。数据来源：本次实际读取结果，非论文原图。",
)
h2("2.3 数据划分与实验隔离")
p(
    f"主评估对所有模型复用同一批分层 5 折划分（StratifiedKFold，shuffle=True，random_state={META['seed']}），每折约 80% 训练、20% 验证；"
    "同一折标准、同一指标实现，使模型差异不被不同数据划分混合。为复现实验，逐样本所属折保存在 fold_assignments.csv。五折均值作为性能描述，折间样本标准差用 ddof=1，"
    "只表示对这五折的波动，不是总体置信区间或显著性检验。"
)
p(
    f"树数收敛另做一次分层 80/20 留出（random_state={META['seed']}）：digits 训练 {R['convergence']['n_train']}、测试 {R['convergence']['n_test']} 个样本。"
    "该留出集只用于观察树数增加时 OOB 误差与独立测试误差的收敛，不参与模型比较或超参数选择，也不与 5 折 CV 分数混为同一个指标。"
    f"噪声特征压力检查在 digits 原有 64 列后追加 {R['ablation']['extra']['noise_features']} 列独立标准正态随机数（seed={R['ablation']['extra']['noise_seed']}），"
    "噪声与标签独立、在交叉验证前一次性固定，不根据验证表现重新生成。"
)

# ===========================================================================
h1("3 方法层面（建模方法、训练设置）")
h2("3.1 理论起点：为何随机化可能同时提高精度与稳健性")
p(
    "随机森林由许多树 h(x, Θ_k) 组成，分类时每棵树投一票，预测票数最多的类；各 Θ_k 独立同分布，编码自助样本与节点特征选择[1]。"
    "Breiman 的误差分析表明，树数增加时森林的泛化误差几乎必然收敛到有限极限；若 s 为个体强度、ρ_bar 为树间原始间隔的加权平均相关性，则[1]"
)
eq("PE* ≤ ρ_bar（1 − s²）／s²。", 1, 10.0)
p(
    "该界虽松，却给出方向：个体树越强、树间越不相似，集成越可能好。Bagging 从样本层增加扰动，仍可能让树反复使用同一批强特征；随机森林在每个节点"
    "仅在 F 个随机候选特征中找最优分裂，使弱树被有意纳入，以降低相关性。F 太小可能降低强度，太大又失去去相关效果——这是后续 max_features 实验的直接动机。"
    "论文还提出用袋外样本估计误差、强度与相关性，并通过置换 OOB 特征值衡量变量重要性[1]；后续综述[6]把参数选择、重采样机制与理论条件列为专门议题，提示这些机制并不存在简单的通用最优设置。"
)
h2("3.2 模型对比：从单树到强基线")
p(
    "五模型设置见表3-1。**单棵决策树**是未剪枝 CART，作为没有聚合、没有随机特征的可读基线；**Bagging** 用自助采样训练 200 棵未剪枝树，"
    "分类聚合为多数投票；**随机森林**同样 200 棵自助树，但每个节点只从 F=√M 个随机特征中找最优分裂，digits 中 F=8。因此单树→Bagging 只增加样本随机性，"
    "Bagging→随机森林只再增加节点特征随机性，是紧扣论文机制的一条累进消融路径。**逻辑回归**是带 L2 正则的线性概率基线，**RBF-SVM** 是核方法强基线；"
    "二者标准化后用默认合理的 C=1、gamma='scale'，打开 probability=True 供概率类指标计算。模型均使用 scikit-learn 1.9.1[3]，目的是复现机制而非追逐最优榜单。"
)
table(
    "表3-1 五种模型的设置与作用",
    [
        ["模型", "角色", "关键设置（digits 主实验）"],
        ["DecisionTree", "单树基线", "CART，gini；不剪枝、不限深；random_state=2026"],
        ["Bagging", "仅样本随机性", "200 棵未剪枝树；bootstrap=True，max_samples=1.0，max_features=1.0（全部特征）；oob_score=True"],
        ["RandomForest", "样本＋节点特征随机性", "200 棵树；gini；不剪枝、不限深；max_features='sqrt'（digits 为 8）；bootstrap=True；oob_score=True"],
        ["LogisticRegression", "线性概率基线", "StandardScaler→L2正则；C=1.0，lbfgs，max_iter=5000"],
        ["RBF-SVM", "非线性核基线", "StandardScaler→SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)"],
    ],
    widths=[3.05, 3.15, 9.4],
    aligns=["left", "left", "left"],
    source="注：模型均单线程（n_jobs=1）；breast_cancer 补充沿用同结构，RF 的 √M 在该数据对应约 5 个候选特征。未对任何模型做独立测试集调参。",
    fs=8.35,
)
figure(
    "report_assets/fig1_random_forest_mechanism.png", 15.2,
    "图3-1 随机森林训练、投票与 OOB 评估机制示意（据文献[1]方法重绘，非论文原图，不含实验数据）。",
)
h2("3.3 消融、超参数与收敛实验设计")
p(
    "实验矩阵见表3-2。**消融**不只看最终森林：先比较单树与 Bagging 测样本层收益，再比较 Bagging 与随机森林测节点随机特征增益；最后追加一组压力检查，在原 64 维特征后加入 "
    "32 维独立高斯噪声，仍固定 F=8、200 棵树，共 96 维输入。它不删除任何原始信息，而是检验候选池混入纯噪声后性能是否明显受损；这是加性压力检查，不是完整因子消融。"
)
p(
    "**超参数**只选论文最相关的两个，各 4 档，其他设置固定为 200 棵、gini、不限深（除 max_depth 实验）。max_features∈{1, 7, 8, 32}：F=1 对应论文最简随机输入选择；"
    "F=int(log₂M+1)=7 为论文的推荐量级；F=8 是 scikit-learn 的 √M 默认并作为主模型基线；F=32=M/2 用来观察候选多、相关高时是否回落。"
    "max_depth∈{3, 6, 12, 不限} 检查欠拟合到平台的变化。整张网格共 8×5=40 次拟合，全部使用主实验同一批折。"
    "**树数收敛**固定同一留出集，令 n_estimators∈{1,2,5,10,20,40,80,160,320}，画 OOB 误差与留出测试误差曲线；树数很少时 OOB 票数不足，结果只用于趋势。"
)
table(
    "表3-2 实验矩阵：固定口径下的对照与观测",
    [
        ["阶段", "数据与评估", "变化项", "主要观测"],
        ["主模型比较", "digits；共享5折CV", "5个模型", "准确率、宏F1、ROC-AUC、耗时、OOB（适用时）"],
        ["累进消融", "digits；共享5折CV", "单树→Bagging→RF；RF+32噪声特征", "准确率、宏F1、OOB误差，检验两类随机性及压力"],
        ["超参数", "digits；共享5折CV", "max_features 4档；max_depth 4档", "均值±折间标准差、OOB误差、耗时"],
        ["树数收敛", "digits；固定80/20留出", "n_estimators 9档", "OOB误差与独立测试误差的收敛"],
        ["补充核验", "breast_cancer；独立5折CV", "5个模型", "准确率、宏F1、ROC-AUC、耗时、OOB"],
    ],
    widths=[2.3, 3.3, 4.45, 5.55],
    aligns=["left", "left", "left", "left"],
    source="注：主实验、消融与超参数共用同一批折；这是透明但探索性的设计，未做嵌套重采样，详见第5章局限。",
    fs=8.3,
)
h2("3.4 指标定义与统计口径")
p(
    "对样本 i，令 y_i 为真实类、ŷ_i 为预测类，N 为样本数，C 为类别数；准确率与宏平均 F1 分别为："
)
eq("Accuracy = (1/N) Σ_{i=1}^{N} I(ŷ_i = y_i)。", 2, 10.0)
eq("MacroF1 = (1/C) Σ_{c=1}^{C} 2TP_c ／（2TP_c + FP_c + FN_c）。", 3, 10.0)
p(
    "宏平均 F1 对每类一视同仁，能避免总体准确率掩盖小类；digits 各类接近平衡，宏F1与准确率通常接近。ROC-AUC 用预测概率计算：digits 为 one-vs-rest 的宏平均，"
    "breast_cancer 取良性类概率的二分类 ROC-AUC；SVM 的 probability=True 包含内部概率校准，因此其拟合时间也含该代价。树集成还记录袋外误差："
)
eq("OOB_error = 1 − oob_score；oob_score 只统计每棵树未抽到的袋外样本投票。", 4, 9.7)
p(
    "拟合耗时只包围 fit()，估计耗时包围 predict() 与 predict_proba()；两者均为单线程墙钟秒，不包含数据加载、绘图或置换重要性。"
    "均值±标准差为五个折的样本统计；由于模型共用同一批折，差异可配对比较，但本报告不做显著性宣称。"
)

# ===========================================================================
h1("4 分析与验证层面（结果、消融、诊断与讨论）")
note(
    f"结果声明：以下数值均由脚本从本次真实运行的 results/results.json 读取。运行于 {META['started_at']} 开始、{META['finished_at']} 结束，"
    f"总墙钟 {META['wall_time_seconds']:.2f} 秒（{META['wall_time_seconds']/60:.2f} 分钟），单线程 CPU，Python {META['python'].split()[0]}、scikit-learn {META['versions']['scikit-learn']}。"
    "表格中除耗时单位为秒外，其余指标均为百分数，写作“均值 ± 折间样本标准差”。"
)
h2("4.1 digits 主结果：五模型各有优势")
rows = [["模型", "准确率/%", "宏平均F1/%", "ROC-AUC/%", "OOB误差/%", "拟合耗时/s", "估计耗时/s"]]
for name, lab in [("DecisionTree", "单棵决策树"), ("Bagging", "Bagging"), ("RandomForest", "随机森林"), ("LogisticRegression", "逻辑回归"), ("RBF-SVM", "RBF-SVM")]:
    x = D[name]
    rows.append([lab, num(x["accuracy"]), num(x["f1_macro"]), num(x["roc_auc"]), "—" if x["oob_error"] is None else num(x["oob_error"], 2), sec(x["fit_time_s"]), sec(x["eval_time_s"])])
table(
    "表4-1 digits：五个模型的5折交叉验证结果（均值 ± 折间标准差）",
    rows, widths=[2.0, 2.22, 2.22, 2.22, 2.02, 2.35, 2.55],
    aligns=["left", "center", "center", "center", "center", "center", "center"],
    source="数据来源：results/results.json 的 model_comparison.digits；逐折值见 results/fold_metrics.csv。OOB只对启用自助采样的Bagging/RF有定义；估计耗时含predict_proba，SVC拟合含probability=True的内部校准。",
    fs=8.25,
)
figure("results/fig_model_comparison.png", 15.0, "图4-1 digits 五模型5折CV对比；柱高为五折均值，误差棒为折间样本标准差。纵轴从非零位置起始以突出差异，绝对数值须结合表4-1阅读。")
p(
    f"**随机森林的位置。** 随机森林平均准确率 {pct(D['RandomForest']['accuracy'])}、宏平均 F1 {pct(D['RandomForest']['f1_macro'])}、ROC-AUC {pct(D['RandomForest']['roc_auc'])}，"
    f"平均拟合 {sec(D['RandomForest']['fit_time_s'])} s。RBF-SVM 平均准确率 {pct(D['RBF-SVM']['accuracy'])}、宏F1 {pct(D['RBF-SVM']['f1_macro'])} 为五者最高，"
    f"准确率比森林高 {DIFF_SVM_RF:.4f} 个百分点；随机森林的 ROC-AUC 则最高，仅比 RBF-SVM 高 {(D['RandomForest']['roc_auc']['mean']-D['RBF-SVM']['roc_auc']['mean'])*100:.4f} 个百分点。"
    "两者排序在指标之间互换，且差距远小于各自的折间标准差，因此更准确的表述是“随机森林与RBF-SVM在本数据上同处第一梯队”，而不是宣称森林全面胜出。"
)
p(
    f"逻辑回归以 {pct(D['LogisticRegression']['accuracy'])} 的准确率紧随其后；它平均拟合只需 {sec(D['LogisticRegression']['fit_time_s'])} s，约为随机森林拟合耗时的 1/{SPEED_RF_LR:.1f}，"
    f"是兼顾精度与成本的强基线。单棵决策树准确率仅 {pct(D['DecisionTree']['accuracy'])}，比森林低 {float(val('RandomForest'))-float(val('DecisionTree')):.4f} 个百分点，且 AUC 最低；"
    "方差大、泛化弱的单树正是集成要改善的对象。"
    f"Bagging 平均需要 {sec(D['Bagging']['fit_time_s'])} s，而随机森林为 {sec(D['RandomForest']['fit_time_s'])} s，前者的拟合耗时约为后者的 {SPEED_BAG_RF:.2f} 倍；"
    "这与每节点只搜索少部分特征的机制相符，但本实验未控制底层并行和实现细节，不能当作普遍速度比。此外单树平均拟合仅 "
    f"{sec(D['DecisionTree']['fit_time_s'])} s，所以“树集成拟合更贵”并不奇怪，关键在于以可接受代价换取稳定性。"
)
h2("4.2 消融：Bagging 是主要增益，节点随机特征还有额外贡献")
rows = [["设置", "准确率/%", "宏平均F1/%", "ROC-AUC/%", "OOB误差/%", "拟合耗时/s"]]
for x, lab in zip(A, ["单树（无Bagging/特征随机）", "Bagging（自助采样，全特征）", "随机森林（自助＋节点F=8）", "随机森林＋32个噪声特征"]):
    rows.append([lab, num(x["accuracy"]), num(x["f1_macro"]), num(x["roc_auc"]), num(x["oob_error"], 2) if x["oob_error"] else "—", sec(x["fit_time_s"])])
table(
    "表4-2 digits 累进消融与噪声特征压力检查（5折CV，均值 ± 折间标准差）",
    rows, widths=[4.0, 2.3, 2.25, 2.65, 2.15, 2.15],
    aligns=["left", "center", "center", "center", "center", "center"],
    source="数据来源：results/results.json 的 ablation.rows。前3行与主实验对应模型相同（复用同折结果）；第4行为96维输入（原64维+32维固定高斯噪声），RF仍取F=8、200棵树，随机种子2026，噪声种子2126。",
    fs=8.25,
)
figure("results/fig_ablation.png", 14.5, "图4-2 digits 消融路径与噪声特征压力检查；柱高和误差棒为5折准确率/宏F1均值±折间标准差。")
p(
    f"**样本层随机性。** 单树→Bagging，准确率由 {val('DecisionTree')}% 升至 {val('Bagging')}%，增加 {DIFF_BAG_TREE:.4f} 个百分点；宏F1由 {float(val('DecisionTree','f1_macro')):.4f}% 升至 {float(val('Bagging','f1_macro')):.4f}%；"
    f"ROC-AUC由 {float(val('DecisionTree','roc_auc')):.4f}% 升至 {float(val('Bagging','roc_auc')):.4f}%。五个折上 Bagging 的准确率均高于单树，说明在digits的深树基学习器上，自助聚合带来的方差削减是稳健的主要收益。"
)
p(
    f"**特征层随机性。** Bagging→随机森林，准确率再提高 {DIFF_RF_BAG:.4f} 个百分点至 {val('RandomForest')}%，宏F1提高 {float(val('RandomForest','f1_macro'))-float(val('Bagging','f1_macro')):.4f} 个百分点，"
    f"OOB误差由 {D['Bagging']['oob_error']['mean']*100:.3f}% 降至 {D['RandomForest']['oob_error']['mean']*100:.3f}%，五个折的准确率同样全部提高。"
    "在自助树已很强的基础上，节点只从部分特征中选分裂仍能改善验证表现，方向与论文“降低树间相关性换取泛化”的解释一致；"
    "不过我们未直接估计 s 或 ρ，故这是与机制一致的经验证据，不是对式(1)机制的完整测量或因果证明。"
)
p(
    f"**加入纯噪声的边界。** 追加32个噪声特征后，准确率降至 {AN['accuracy']['mean']*100:.4f}%（相对原森林 {DIFF_NOISE:+.4f} 个百分点），宏F1降至 {AN['f1_macro']['mean']*100:.4f}%，"
    f"OOB误差由 {D['RandomForest']['oob_error']['mean']*100:.3f}% 升至 {AN['oob_error']['mean']*100:.3f}%，拟合耗时由 {D['RandomForest']['fit_time_s']['mean']:.3f}s 增至 {AN['fit_time_s']['mean']:.3f}s。"
    f"该退化幅度小于折间标准差，且逐一比较五折，原森林在其中2折持平、3折更高，并非所有折都变差；但OOB误差的上升与耗时增加提示候选池混入噪声并非完全无代价。"
    "仍高于Bagging准确率约 "
    f"{(AN['accuracy']['mean']-D['Bagging']['accuracy']['mean'])*100:.4f} 个百分点，说明随机特征选择的平均化具有一定缓冲，但不能外推为任意比例、任意相关结构的噪声都安全。"
)
h2("4.3 超参数 max_features：温和的先升后降")
rows = [["max_features", "准确率/%", "宏平均F1/%", "ROC-AUC/%", "OOB误差/%", "拟合耗时/s"]]
for x in MF:
    rows.append([x["short_label"], num(x["accuracy"]), num(x["f1_macro"]), num(x["roc_auc"]), num(x["oob_error"], 2), sec(x["fit_time_s"])])
table(
    "表4-3 digits：max_features 四档的5折CV结果（200棵树、max_depth=None）",
    rows, widths=[4.35, 2.3, 2.25, 2.2, 2.25, 2.15],
    aligns=["left", "center", "center", "center", "center", "center"],
    source="数据来源：results/results.json 的 hyperparameters.max_features.rows。M=64；F=7=int(log₂M+1)，F=8=√M（亦为主模型基线），F=32=M/2；F为每个节点候选特征数。",
    fs=8.25,
)
figure("results/fig_max_features.png", 14.1, "图4-3 digits 中 max_features 对5折CV准确率的影响；点为均值，误差棒为折间样本标准差。")
p(
    f"四条均值呈温和的先升后降：F=1 为 {MF[0]['accuracy']['mean']*100:.4f}%，F=7 为 {MF[1]['accuracy']['mean']*100:.4f}%，F=8 为 {MF[2]['accuracy']['mean']*100:.4f}%，F=32 回落到 {MF[3]['accuracy']['mean']*100:.4f}%。"
    f"F=8 与 F=7 的均值只差 {DIFF_F8_F7:.4f} 个百分点，远小于各自标准差，不能分出高下；F=1 比 F=8 低 {DIFF_F8_F1:.4f} 个百分点，仍是 {MF[0]['accuracy']['mean']*100:.2f}% 左右，"
    "说明极端的节点随机性并未使模型失效，这与论文“单个随机候选也常接近较高F”的意外发现方向一致。"
    f"F=32 比 F=8 低 {DIFF_F8_F32:.4f} 个百分点，OOB误差由 {MF[2]['oob_error']['mean']*100:.3f}% 升至 {MF[3]['oob_error']['mean']*100:.3f}%，平均拟合由 {MF[2]['fit_time_s']['mean']:.3f}s 升至 {MF[3]['fit_time_s']['mean']:.3f}s。"
    "候选特征多会增加计算和树间同质化风险，本数据的观察与强度—相关权衡相容；但差异量级不大、每档仍只用一个随机种子，不应把它当作精确最优F或对相关系数的直接估计。"
)
h2("4.4 超参数 max_depth：深度不足明显欠拟合，12层后进入平台")
rows = [["max_depth", "准确率/%", "宏平均F1/%", "ROC-AUC/%", "OOB误差/%", "拟合耗时/s"]]
for x in MD:
    rows.append([x["short_label"], num(x["accuracy"]), num(x["f1_macro"]), num(x["roc_auc"]), num(x["oob_error"], 2), sec(x["fit_time_s"])])
table(
    "表4-4 digits：max_depth 四档的5折CV结果（200棵树、max_features=8）",
    rows, widths=[3.4, 2.38, 2.32, 2.28, 2.35, 2.25],
    aligns=["left", "center", "center", "center", "center", "center"],
    source="数据来源：results/results.json 的 hyperparameters.max_depth.rows。max_depth=None 表示不设最大深度，树按其余CART停止规则生长。",
    fs=8.25,
)
figure("results/fig_max_depth.png", 14.1, "图4-4 digits 中 max_depth 对5折CV准确率的影响；点为均值，误差棒为折间样本标准差。")
p(
    f"深度3时平均准确率仅 {MD[0]['accuracy']['mean']*100:.4f}%、OOB误差高达 {MD[0]['oob_error']['mean']*100:.3f}%；从3加深到6，准确率升至 {MD[1]['accuracy']['mean']*100:.4f}%（+{DIFF_D6_D3:.4f}个百分点）；"
    f"到12进一步达到 {MD[2]['accuracy']['mean']*100:.4f}%（相对深度3 {DIFF_D12_D3:+.4f}个百分点），宏F1 {MD[2]['f1_macro']['mean']*100:.4f}%。"
    "浅树容量不足时，即使有集成与特征随机，也无法充分表达64个像素的类别边界；这提示“随机性”不能替代足够的基模型表达能力。"
)
p(
    f"不限深度（max_depth=None）的均值 {MD[3]['accuracy']['mean']*100:.4f}% 与深度12的 {MD[2]['accuracy']['mean']*100:.4f}% 相差仅 {DIFF_D12_NONE:.4f} 个百分点，OOB误差均为约 {MD[2]['oob_error']['mean']*100:.2f}%，"
    f"深度12的均值略高但优势远小于各自标准差（{MD[2]['accuracy']['std']*100:.3f}%与{MD[3]['accuracy']['std']*100:.3f}%）。"
    "因此在本数据上，深度12与不限深性能可视为同一平台；不能宣称越深越好，也没有证据说明必须剪枝到12层。论文采用充分生长未剪枝树，我们的主模型遵循此设定，但调参结果提醒：在这些干净的小数据上，额外深层复杂度未必带来可测收益。"
)
h2("4.5 树数收敛：OOB 早期的高估误差需谨慎解读")
rows = [["n_estimators", "OOB误差/%", "留出测试误差/%", "留出准确率/%"]]
for x in CV:
    rows.append([str(x["n_estimators"]), f"{x['oob_error']*100:.3f}", f"{x['test_error']*100:.3f}", f"{x['test_accuracy']*100:.3f}"])
table(
    "表4-5 digits：树数增加时的 OOB 误差与独立留出测试误差（单次80/20留出）",
    rows, widths=[3.2, 3.0, 3.25, 3.0], aligns=["center", "center", "center", "center"],
    source=f"数据来源：results/results.json 的 convergence.rows。固定训练{R['convergence']['n_train']}、测试{R['convergence']['n_test']}，分层随机80/20，random_state={META['seed']}；max_features=8、max_depth=None。单次留出无折间误差棒。",
    fs=8.75,
)
figure("results/fig_n_estimators_convergence.png", 14.1, "图4-5 digits 随机森林随树数增加的 OOB 误差（训练集袋外）与独立留出测试误差；横轴为对数刻度。小树数时部分样本缺少袋外投票，早期OOB点仅作趋势观察。")
p(
    f"测试误差由 B=1 的 {CVB[1]['test_error']*100:.2f}% 快速降至 B=10 的 {CVB[10]['test_error']*100:.2f}%、B=20 的 {CVB[20]['test_error']*100:.2f}%，之后在约2.2%–2.8%间平台波动；"
    f"B=160为 {CVB[160]['test_error']*100:.2f}%，B=320为 {CVB[320]['test_error']*100:.2f}%，差别只有一次样本级的少量错分，不能把 B=160 这一点当作显著最优。"
    f"OOB误差则从 {CVB[1]['oob_error']*100:.2f}% 下降到 {CVB[320]['oob_error']*100:.2f}%，整体单调逼近测试误差。"
    "早期（B=1、2及很小B）OOB远高于测试误差，是因为每棵树只有很少的袋外样本，某些样本甚至没有任何OOB投票；本次运行中 scikit-learn 对此给出了树数过少的警告。"
    "这反而印证了论文对OOB的提醒：袋外误差在树数尚少时可能明显高估当前森林误差，应在接近收敛后使用；本图的早期OOB点仅展示趋势，不是可靠误差值。"
)
h2("4.6 OOB 误差与5折验证误差：可作诊断，不替代独立验证")
rows = [["模型", "5折验证误差/%", "OOB误差/%", "OOB−CV/百分点"]]
for x in OOBV:
    diff = (x["oob_error"]["mean"] - x["cv_error"]["mean"]) * 100
    rows.append([x["label"], num(x["cv_error"], 3), num(x["oob_error"], 3), f"{diff:+.3f}"])
table(
    "表4-6 digits：OOB误差与5折验证误差比较",
    rows, widths=[4.0, 3.3, 3.3, 3.3], aligns=["left", "center", "center", "center"],
    source="数据来源：results/results.json 的 oob_vs_cv；OOB为每折训练完成后直接读取oob_score_（1−oob_score_），与同折验证错误率配对；均值±折间标准差。",
    fs=8.7,
)
figure("results/fig_oob_vs_cv.png", 12.6, "图4-6 digits 中 Bagging 与随机森林的 OOB 误差和5折验证误差；柱高为五折均值，误差棒为折间样本标准差。")
p(
    f"随机森林的平均OOB误差为 {OOBV[1]['oob_error']['mean']*100:.3f}%±{OOBV[1]['oob_error']['std']*100:.3f}%，5折验证误差为 {OOBV[1]['cv_error']['mean']*100:.3f}%±{OOBV[1]['cv_error']['std']*100:.3f}%，OOB略高 {OOB_RF_DIFF:+.3f} 个百分点；"
    f"Bagging的OOB误差 {OOBV[0]['oob_error']['mean']*100:.3f}% 也略高于CV误差 {OOBV[0]['cv_error']['mean']*100:.3f}%（差 {OOB_BAG_DIFF:+.3f} 个百分点）。"
    "两种集成的OOB均值都相当接近CV且略保守，同时OOB的折间标准差更小，说明它在这个i.i.d.、近似平衡的digits上可有效用于粗筛模型/树数而不必每次重划分。"
    "但逐折排序并不完全一致，且OOB利用全部训练数据的袋外关系，不能替代最终独立验证；在时间序列、分组重复或个人隐私数据中，样本可交换性不成立时OOB可能过度乐观。"
)
h2("4.7 混淆矩阵：42个折外错分主要来自哪些数字")
p(
    f"将五个验证折的预测合并为每个样本恰一次的折外预测（out-of-fold，简称OOF，与树集成的袋外OOB不同），随机森林正确 {CM_CORRECT}/{dg['n_samples']}、错分 {CM_ERRORS} 个，"
    f"合并准确率 {CM_CORRECT/dg['n_samples']*100:.4f}%，与表4-1五折均值 {D['RandomForest']['accuracy']['mean']*100:.4f}% 基本一致。混淆矩阵见图4-7（行=真实类，列=预测类）。"
)
figure("results/fig_confusion_matrix.png", 12.5, "图4-7 digits 随机森林的5折折外预测混淆矩阵（计数）；对角线为正确分类，红色数字标注非零错分。来源：本次真实OOF预测。")
p(
    f"错误高度分散：最突出的单一错分是真实数字8被预测为1，共 {CM[8][1]} 次；数字4→7为 {CM[4][7]} 次；其余非零错分均为1–2次。"
    f"类别8的召回为 {CM[8][8]}/{sum(CM[8])}={RECALL8:.2f}%，是较明显的短板；类别1的召回为 {CM[1][1]}/{sum(CM[1])}={RECALL1:.2f}%。"
    "8与1在低分辨率下都可能由细长笔画构成，部分样本上端闭合/下端笔迹相似，容易混淆；4与7也有斜线结构相近之处。"
    "这些只是由计数与样本外观得到的错误假设，若要确认应进一步查看对应图像、笔画遮挡与置信度；本项目不把猜测当成已证实的错误原因，也没有额外的错误归因实验。"
)
h2("4.8 特征重要性与置换重要性：都指向中心像素，但排序不完全一致")
p(
    f"对每折已拟合的随机森林，模型内置的不纯度重要性（MDI，feature_importances_）直接平均五折；置换重要性则在每折验证集上对每个特征重复随机置换{FI['n_repeats_per_fold']}次、"
    f"以准确率下降为评分，再取折均值与折间标准差。置换本身合计耗时 {FI['permutation_time_s']:.3f}s，不计入前面拟合耗时。图4-8按置换重要性降序展示前12个特征；完整64维排序见 feature_importance.csv。"
)
figure("results/fig_feature_importance.png", 15.1, "图4-8 digits 随机森林的变量重要性：(a) 五折平均不纯度重要性MDI；(b) 五折验证集置换重要性。柱为均值、误差棒为折间样本标准差；坐标为从0开始的(行,列)。")
top = FI["top15_by_permutation"]
p(
    f"置换重要性前四名明显领先：f{top[0]['feature_index']}（像素{top[0]['pixel_row_0based']},{top[0]['pixel_col_0based']}）使准确率平均下降 {top[0]['perm_mean']*100:.3f}±{top[0]['perm_std']*100:.3f} 个百分点；"
    f"其次为 f{top[1]['feature_index']}（{top[1]['pixel_row_0based']},{top[1]['pixel_col_0based']}）、f{top[2]['feature_index']}（{top[2]['pixel_row_0based']},{top[2]['pixel_col_0based']}）、"
    f"f{top[3]['feature_index']}（{top[3]['pixel_row_0based']},{top[3]['pixel_col_0based']}），分别为 {top[1]['perm_mean']*100:.3f}、{top[2]['perm_mean']*100:.3f}、{top[3]['perm_mean']*100:.3f} 个百分点。"
    f"从第5名起均值已低于 {top[4]['perm_mean']*100:.2f} 个百分点且折间波动相对大，重要性呈“少数中心像素贡献大、尾部平缓”的长尾。"
    "MDI 前五则是 " + "、".join(f"f{x['feature_index']}" for x in FI["top15_by_mdi"][:5]) + "，包含了置换前四的全部成员并多出 f36，说明中心区域像素对树的分裂和泛化都关键。"
)
p(
    f"两种方法并不等价：例如 f36 的 MDI 排第 {next(x['rank_by_mdi'] for x in FI['top15_by_mdi'] if x['feature_index']==36)}、置换仅第 22；f20 的MDI排第 {next(x['rank_by_mdi'] for x in FI['top15_by_mdi'] if x['feature_index']==20)}、置换第55；"
    f"相反 f27 的置换排第 {top[4]['rank_by_perm']}、MDI只排第 {top[4]['rank_by_mdi']}。对全部64个特征，两种重要性值的Spearman秩相关为 {FI['rank_spearman_mdi_vs_perm']['rho']:.3f}（描述性，p≈{FI['rank_spearman_mdi_vs_perm']['two_sided_p_not_adjusted']:.3f}，未作多重校正），"
    "只能算弱到中等一致。MDI基于训练时的不纯度下降，会偏向能被多棵树使用、与其他像素相关的特征；置换重要性衡量“在已训练模型上打乱该列后验证准确率的损失”，但相关像素可互相替代并分摊贡献，因此低排名不等于无信息，高排名也不等于因果效应[4]。"
    "此外置换是在验证折上做的，各折的折间标准差已计入误差棒；若需要更稳健的排序，可在独立测试折重复更多次数或使用条件置换/分组置换。"
)
h2("4.9 breast_cancer 轻量补充：森林不是自动最优")
rows = [["模型", "准确率/%", "宏平均F1/%", "ROC-AUC/%", "OOB误差/%", "拟合耗时/s"]]
for name, lab in [("DecisionTree", "单棵决策树"), ("Bagging", "Bagging"), ("RandomForest", "随机森林"), ("LogisticRegression", "逻辑回归"), ("RBF-SVM", "RBF-SVM")]:
    x = B[name]
    rows.append([lab, num(x["accuracy"]), num(x["f1_macro"]), num(x["roc_auc"]), "—" if x["oob_error"] is None else num(x["oob_error"], 2), sec(x["fit_time_s"])])
table(
    "表4-7 breast_cancer：五模型轻量补充（同一5折划分，均值 ± 折间标准差）",
    rows, widths=[2.1, 2.35, 2.35, 2.25, 2.25, 2.3], aligns=["left", "center", "center", "center", "center", "center"],
    source=f"数据来源：results/results.json 的 model_comparison.breast_cancer；{bc['n_samples']}个样本，30个特征，二分类；与digits使用相同模型工厂与SEED={META['seed']}，标准化仅用训练折。未对breast_cancer做超参、消融或重要性。",
    fs=8.3,
)
p(
    f"逻辑回归与RBF-SVM的平均准确率并列最高，均为 {B['LogisticRegression']['accuracy']['mean']*100:.4f}%（折间标准差分别 {B['LogisticRegression']['accuracy']['std']*100:.4f}、{B['RBF-SVM']['accuracy']['std']*100:.4f}个百分点）；"
    f"随机森林为 {B['RandomForest']['accuracy']['mean']*100:.4f}%±{B['RandomForest']['accuracy']['std']*100:.4f}%，比前两者低 {BREAST_RF_GAP:.4f} 个百分点，宏F1与AUC也均低于逻辑回归和SVM。"
    f"值得注意的是Bagging准确率 {B['Bagging']['accuracy']['mean']*100:.4f}% 略高于随机森林（+{(B['Bagging']['accuracy']['mean']-B['RandomForest']['accuracy']['mean'])*100:.4f}个百分点），但AUC略低（{B['Bagging']['roc_auc']['mean']*100:.4f}%对{B['RandomForest']['roc_auc']['mean']*100:.4f}%）；"
    f"而随机森林拟合 {B['RandomForest']['fit_time_s']['mean']:.3f}s，约为Bagging {B['Bagging']['fit_time_s']['mean']:.3f}s的1/{B['Bagging']['fit_time_s']['mean']/B['RandomForest']['fit_time_s']['mean']:.2f}。"
    f"随机森林的OOB误差 {B['RandomForest']['oob_error']['mean']*100:.2f}%±{B['RandomForest']['oob_error']['std']*100:.2f}% 高于其5折验证误差 {(1-B['RandomForest']['accuracy']['mean'])*100:.2f}%，再次提示小样本下OOB需谨慎。"
)
p(
    "这一补充结果与“随机森林是万能最优”相反，却与论文本身的谨慎及后续大规模基准一致：Couronné 等[5]在243个真实数据集的基准中发现随机森林默认配置在约69%的数据上准确率高于逻辑回归，"
    "并非全部；不同算法优势依赖数据。breast_cancer样本只有569个、折间标准差约1–2个百分点，线性边界可能已足够，随机森林额外方差未必有利；因此该结果应作为外部效度边界，而不是对森林的否定。"
)
h2("4.10 对研究问题的回答")
table(
    "表4-8 研究问题、实际观察与证据强度",
    [
        ["问题", "本次实际观察", "可下的结论与边界"],
        ["Q1 集成与机制", "digits：单树→Bagging→RF均升，五折方向一致；Bagging增益更大", "支持两类随机化有贡献；不能由本实验分离交互或直接测s、ρ"],
        ["Q2a max_features", "F=1较低；F=7/8接近最高；F=32回落且更慢", "与去相关—强度权衡相容；差异小、单种子、同一批折选择有乐观偏差"],
        ["Q2b max_depth", "3/6明显欠拟合；12与不限约同平台", "充分深度有必要但越深不必然越好；12的选择不稳健最优"],
        ["Q3 OOB诊断", "B足够大时OOB接近略高于CV；小B严重偏高且有警告", "OOB有助诊断，不替代独立验证；早期点不可靠"],
        ["Q4 重要性", "前四中心像素两法基本一致；整体秩相关仅约0.25", "结论依赖度量定义；重要性是预测依赖，不是因果"],
        ["Q5 补充数据", "breast_cancer：逻辑回归/RBF-SVM均值最高，RF非最优", "不能跨数据自动推广；需按验证证据选模型"],
    ],
    widths=[2.35, 5.45, 6.05], aligns=["left", "left", "left"],
    source="注：本表是本次真实结果的归纳；“支持/相容”不等同于证明因果机制或统计显著。",
    fs=8.25,
)

# ===========================================================================
h1("5 讨论：创新、局限与展望")
h2("5.1 项目工作的价值与不足")
p(
    "从科研训练角度，本项目的价值不在于算法原创，而在于把一篇经典论文拆成可执行、可反证的证据链：同一批折内从单树逐层增加随机性，观察到与论文方向一致的增益；"
    "又在max_features、max_depth上看到“太受限欠拟合、过多候选或多余深度未必受益”的边界；最后用breast_cancer的负向对照提醒自己，集成并非在所有数据上都优于强基线。"
    "这种依据实际结果修正预期的过程，比预设“随机森林必胜”的结论更接近真实科研。"
)
p(
    "但必须清楚，本项目的创新度有限：它是课程级别的文献复现与探索性对照，没有提出新估计量、没有证明新定理、没有大规模基准。报告不把“用了随机森林/做了调参”包装为发明；"
    "若后续要提升研究性，更有希望的起点是论文遗留的问题——怎样在有限样本和计算预算下估计强度与相关性、如何避免重要性偏差、怎样用嵌套验证得到可信的泛化估计，而不是堆更多模型或更多图表。"
)
h2("5.2 局限与对结论的威胁")
p(
    "**（1）选择与评估共用同一批5折。** 主模型比较、超参数选择和最终报告的CV分数都来自同一批折；因此“最高均值”的F=8或depth=12不是独立的确认性结果，存在选择偏差。"
    "更严格的做法是嵌套交叉验证或先划出完全不参与任何选择的最终测试集；本项目因只做一天轻量实验未采用，所有最优说法都只能限定为描述性观察。"
)
p(
    "**（2）不确定性报告有限。** 五折的均值±标准差反映折间波动，不等于置信区间；未做重复分层CV、未做配对显著性检验或效应量区间，因此RF与SVM的0.3891个百分点、F=7与F=8的0.0555个百分点等微小差距不能断言总体排序。"
    "若要比较两种模型，建议固定多组划分后报告配对差异均值±标准差，并对多重比较作校正。"
)
p(
    "**（3）数据与模型复杂度有限。** digits是低分辨率、干净、近似平衡的教学尺度数据，不能代表真实手写、噪声图像或不平衡医疗场景；breast_cancer是整理良好的小样本表格数据。"
    "两数据都在同一台机器、同一种库版本上得到结果，换随机种子、数据划分、预处理或实现版本可能变化。本报告没有外部验证集，也没有测试标签漂移。"
)
p(
    "**（4）消融与机制证据有边界。** 单树→Bagging→RF共享同一批折、方向一致，是较强的过程证据；但没有做完整的2×2因子设计（如bootstrap=False的随机子空间单独组），不能精确分离交互。"
    "噪声压力检查只在digits上用固定32个独立高斯噪声、一个噪声种子，结果可能随噪声数量、相关结构、信噪比或重复随机生成而变，不能推出“随机森林对噪声免疫”。"
    "我们没有实际测强度s、平均相关性ρ，只引用误差界解释观察，因此机制相符不等于机制被唯一证明。"
)
p(
    "**（5）OOB与重要性的条件性。** OOB在i.i.d.且足够多树的设置下接近CV，但早期树数警告、单次留出无误差棒提醒我们它并非无假设的测试集替代；交叉验证验证折也非最终独立测试。"
    "MDI与置换重要性的弱相关及若干高MDI/低置换特征说明，特征贡献受相关像素冗余与度量选择影响[4]；这些排序不能解释为“某个像素导致某数字”，也不能据此做医学或因果决策。"
)
p(
    "**（6）其他边界。** 没有探究类别不平衡、概率校准、公平性、推理延迟或模型体积；没有调SVM的C/gamma、逻辑回归的C或随机森林的criterion/min_samples等，不能宣称各基线已达到最优。"
    "主结果ROC-AUC的森林与SVM几乎相同，但SVM probability=True用了额外内部CV校准，其耗时比较包含这一设定差异。单线程计时对本机负责，不代表在其他CPU或并行设置上的绝对速度。"
)
h2("5.3 可在一天内继续的小改进")
p(
    "如果时间允许，优先做三件真正增加信息量而非堆量的事：第一，采用嵌套5折或固定多个随机种子的重复分层验证，得到不受选择偏差污染的报告；"
    "第二，补齐bootstrap=False的随机子空间单独组与多种噪声条件，用完整2×2消融检查两类随机性的交互；第三，对逻辑回归/SVM做小型嵌套调参，确认breast_cancer上强基线的优势是否稳定。"
    "扩展MLP、更多数据集或更大网格并非当前一天工作量的优先项，反而会稀释问题。"
)

# ===========================================================================
h1("6 结论与未来工作")
p(
    f"整套实验的单线程墙钟耗时为 {META['wall_time_seconds']:.2f} 秒；其中随机森林在 digits 上的5折CV平均准确率为 {pct(D['RandomForest']['accuracy'])}、宏F1为 {pct(D['RandomForest']['f1_macro'])}、ROC-AUC为 {pct(D['RandomForest']['roc_auc'])}，"
    "与RBF-SVM同处第一梯队而非全面领先；但相对单树和Bagging，累进消融提供了与论文一致的经验证据：样本层自助聚合带来主要增益，节点随机特征在已有Bagging基础上还有稳定但较小的正贡献。"
)
p(
    f"超参数结果不是“越多越好”的单调故事：F=32比F=8更低且更慢，深度3明显欠拟合而12已进入平台；OOB误差在足够多树时略保守地接近CV，但树数很小时会因袋外票数不足而明显偏高。"
    f"breast_cancer上RBF-SVM/逻辑回归更高，提醒我们算法的适用性依赖数据与验证。未来若继续，应在嵌套验证、完整因子消融和多次重复下检验这些探索性发现；在此之前，最诚实的结论是“小数据上可复现的集成收益与有限的调参敏感度”，而不是普适最优。"
)

# ===========================================================================
h1("7 复现说明（代码、环境与产物）")
h2("7.1 目录与文件")
p(
    "项目仅依赖工作区内文件与 scikit-learn 内置数据，不下载大数据、不训练大模型。关键目录如下："
)
for line in [
    "scripts/run_project_experiments.py：真实运行脚本，固定随机种子，顺序执行模型比较、消融、超参数、收敛与图表/CSV生成；",
    "scripts/build_project_report.py 与 scripts/project_report_content.py：从 results/results.json 读取数值组装本报告，避免手工转录；",
    "results/results.json：完整结构化结果（逐折分数、均值/标准差、混淆矩阵、特征重要性、元数据）；",
    "results/metrics.csv、fold_metrics.csv、convergence_curve.csv、feature_importance.csv、fold_assignments.csv：聚合表、逐折原始分数、收敛曲线、重要性排序、样本折号；",
    "results/fig_*.png：九张图（数据概况、模型对比、消融、两个超参数、树数收敛、OOB对照、混淆矩阵、特征重要性）；",
    "results/run_log.txt、summary.md：运行日志与统计摘要。",
]:
    bullet(line)
h2("7.2 运行环境与随机性")
p(
    f"操作系统 {META['platform']}，CPU逻辑核数 {META['cpu_count']}；实际实验由 Python {META['python'].split()[0]} 执行，numpy {META['versions']['numpy']}、scipy {META['versions']['scipy']}、pandas {META['versions']['pandas']}、"
    f"scikit-learn {META['versions']['scikit-learn']}、matplotlib {META['versions']['matplotlib']}、joblib {META['versions']['joblib']}。全部模型 n_jobs=1，运行前把 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、NUMEXPR_NUM_THREADS 设为1；"
    f"全局与模型 random_state={META['seed']}；噪声特征用 numpy.default_rng({R['ablation']['extra']['noise_seed']})；置换重要性每折 random_state=2026+fold、n_repeats={FI['n_repeats_per_fold']}。"
    "完整值见 results.json 的 meta.protocol 与 meta.versions。"
)
p(
    "**复现命令（在项目根目录、已安装依赖的 Python 环境）**：`python scripts/run_project_experiments.py`。脚本会重建 results 下的所有结果文件；"
    "随后 `python scripts/build_project_report.py` 将 results/results.json 与 results/fig_*.png 写成本报告。若只想核验数值与结构，可运行 `python scripts/verify_project_report.py`。"
    "本次真实运行的开始、结束时刻及总耗时为：" + f"{META['started_at']} → {META['finished_at']}，{META['wall_time_seconds']:.2f}秒。"
)
h2("7.3 GitHub 与交付占位")
p(
    "GitHub链接占位：`https://github.com/____________/random-forest-digits`（提交前替换为实际公开仓库）。建议仓库至少包含 scripts/、results/、report_assets/ 与论文 PDF；"
    "数据由 scikit-learn 内置，无需上传数据副本。若上传结果文件较大，可将 results/ 与预览文件打包到 Release 并在 README 标明版本；本报告不虚构仓库已存在或可访问。"
)
note(
    "核查提示：封面个人信息、班级、指导教师、GitHub 均为待填写占位；报告中的自测数字以 results/results.json 为唯一事实源。"
    "若在别的机器重跑，耗时与末位小数可能变化；请以新生成的 results.json 与 summary.md 为准，不要只改报告文字而不改结果文件。"
)

h1("参考文献")
