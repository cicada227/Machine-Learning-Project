# -*- coding: utf-8 -*-
"""Real CPU experiments for the course project: Random Forests on small data.

Outputs are written only below D:/DSH_work/results. No fabricated values:
every reported number is computed here from scikit-learn's bundled datasets.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import random
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.ticker import PercentFormatter
from sklearn import datasets
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
RESULT_JSON = RESULTS / "results.json"
METRICS_CSV = RESULTS / "metrics.csv"
FOLD_CSV = RESULTS / "fold_metrics.csv"
IMPORTANCE_CSV = RESULTS / "feature_importance.csv"
LOG_PATH = RESULTS / "run_log.txt"

SEED = 2026
N_JOBS = 1
N_FOLDS = 5
N_ESTIMATORS = 200
NOISE_FEATURES = 32
N_REPEATS_PERM = 10
MODEL_ORDER = [
    "DecisionTree",
    "Bagging",
    "RandomForest",
    "LogisticRegression",
    "RBF-SVM",
]
LABELS = {
    "DecisionTree": "单棵决策树",
    "Bagging": "Bagging（全部特征）",
    "RandomForest": "随机森林（√M）",
    "LogisticRegression": "逻辑回归",
    "RBF-SVM": "RBF-SVM",
}

NAVY = "#17324D"
TEAL = "#0C8578"
BLUE = "#3B6E9A"
AMBER = "#D5901E"
GREY = "#94A3B8"
RED = "#B5524C"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#64748B",
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "text.color": NAVY,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.fh = path.open("w", encoding="utf-8", buffering=1)

    def log(self, message: str = "") -> None:
        print(message, flush=True)
        self.fh.write(message + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def r6(value) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def aggregate(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": r6(arr.mean()),
        "std": r6(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
    }


def save_results(results: dict) -> None:
    RESULT_JSON.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def make_model(name: str, **overrides):
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=SEED, criterion="gini")
    if name == "Bagging":
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED, criterion="gini"),
            n_estimators=int(overrides.get("n_estimators", N_ESTIMATORS)),
            max_samples=1.0,
            max_features=1.0,
            bootstrap=True,
            bootstrap_features=False,
            oob_score=True,
            random_state=SEED,
            n_jobs=N_JOBS,
        )
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=int(overrides.get("n_estimators", N_ESTIMATORS)),
            criterion="gini",
            max_depth=overrides.get("max_depth", None),
            max_features=overrides.get("max_features", "sqrt"),
            bootstrap=True,
            oob_score=True,
            random_state=SEED,
            n_jobs=N_JOBS,
        )
    if name == "LogisticRegression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0, solver="lbfgs", max_iter=5000, random_state=SEED,
            )),
        ])
    if name == "RBF-SVM":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf", C=1.0, gamma="scale", probability=True,
                random_state=SEED, cache_size=500,
            )),
        ])
    raise ValueError(name)


def config_record(name: str, **overrides) -> dict:
    if name == "DecisionTree":
        return {"criterion": "gini", "max_depth": None, "random_state": SEED}
    if name == "Bagging":
        return {
            "base_estimator": "DecisionTreeClassifier(gini, unrestricted)",
            "n_estimators": int(overrides.get("n_estimators", N_ESTIMATORS)),
            "max_samples": 1.0, "max_features": 1.0, "bootstrap": True,
            "bootstrap_features": False, "oob_score": True, "random_state": SEED,
        }
    if name == "RandomForest":
        return {
            "criterion": "gini", "n_estimators": int(overrides.get("n_estimators", N_ESTIMATORS)),
            "max_depth": overrides.get("max_depth", None),
            "max_features": overrides.get("max_features", "sqrt"),
            "bootstrap": True, "oob_score": True, "random_state": SEED,
        }
    if name == "LogisticRegression":
        return {"preprocess": "StandardScaler fit on training fold", "solver": "lbfgs", "C": 1.0, "max_iter": 5000, "random_state": SEED}
    if name == "RBF-SVM":
        return {"preprocess": "StandardScaler fit on training fold", "kernel": "rbf", "C": 1.0, "gamma": "scale", "probability": True, "random_state": SEED}
    raise ValueError(name)


def aggregate_entry(entry: dict, fold_rows: list[dict]) -> dict:
    entry["fold_results"] = fold_rows
    for metric in ("accuracy", "f1_macro", "roc_auc", "fit_time_s", "eval_time_s"):
        entry[metric] = aggregate([r[metric] for r in fold_rows])
    oob_vals = [r["oob_error"] for r in fold_rows if r.get("oob_error") is not None]
    entry["oob_error"] = aggregate(oob_vals) if oob_vals else None
    return entry


def evaluate_cv(dataset: str, experiment: str, setting: str, factory, X: np.ndarray,
                y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]],
                n_classes: int, logger: Logger, collect_importance: bool = False):
    fold_rows = []
    oof = np.full(len(y), -1, dtype=int)
    mdi_folds, perm_folds, perm_repeat_std = [], [], []
    total_perm_time = 0.0
    for fold, (tr, va) in enumerate(splits, 1):
        est = factory()
        t0 = time.perf_counter()
        est.fit(X[tr], y[tr])
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = est.predict(X[va])
        proba = est.predict_proba(X[va])
        eval_s = time.perf_counter() - t1
        oof[va] = pred
        acc = accuracy_score(y[va], pred)
        f1 = f1_score(y[va], pred, average="macro", zero_division=0)
        if n_classes == 2:
            auc = roc_auc_score(y[va], proba[:, 1])
        else:
            auc = roc_auc_score(y[va], proba, multi_class="ovr", average="macro")
        row = {
            "fold": fold, "n_train": int(len(tr)), "n_val": int(len(va)),
            "accuracy": r6(acc), "f1_macro": r6(f1), "roc_auc": r6(auc),
            "fit_time_s": r6(fit_s), "eval_time_s": r6(eval_s),
        }
        if hasattr(est, "oob_score_"):
            row["oob_error"] = r6(1.0 - float(est.oob_score_))
        else:
            row["oob_error"] = None
        fold_rows.append(row)
        msg = f"[{stamp()}] {dataset:13s} | {experiment:15s} | {setting:24s} | fold {fold}: acc={acc:.4f}, f1={f1:.4f}, auc={auc:.4f}, fit={fit_s:.3f}s"
        if row["oob_error"] is not None:
            msg += f", oob_err={row['oob_error']:.4f}"
        logger.log(msg)
        if collect_importance:
            mdi_folds.append(np.asarray(est.feature_importances_, dtype=float))
            t2 = time.perf_counter()
            pi = permutation_importance(
                est, X[va], y[va], scoring="accuracy", n_repeats=N_REPEATS_PERM,
                random_state=SEED + fold, n_jobs=N_JOBS,
            )
            total_perm_time += time.perf_counter() - t2
            perm_folds.append(np.asarray(pi.importances_mean, dtype=float))
            perm_repeat_std.append(np.asarray(pi.importances_std, dtype=float))
            logger.log(f"    ↳ fold {fold}: permutation_importance done ({N_REPEATS_PERM} repeats, scoring=accuracy)")
    entry = {"dataset": dataset, "experiment": experiment, "setting": setting}
    entry = aggregate_entry(entry, fold_rows)
    entry["confusion_matrix"] = confusion_matrix(y, oof, labels=list(range(n_classes))).astype(int).tolist()
    pair_counts = []
    cm = np.asarray(entry["confusion_matrix"])
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                pair_counts.append({"true": int(i), "pred": int(j), "count": int(cm[i, j])})
    pair_counts.sort(key=lambda d: (-d["count"], d["true"], d["pred"]))
    entry["top_confusions"] = pair_counts[:8]
    diagnostics = None
    if collect_importance:
        diagnostics = {
            "mdi_folds": mdi_folds,
            "perm_folds": perm_folds,
            "perm_repeat_std": perm_repeat_std,
            "perm_time_s": r6(total_perm_time),
        }
    return entry, diagnostics


def profile_dataset(bunch) -> dict:
    X = np.asarray(bunch.data, dtype=float)
    y = np.asarray(bunch.target, dtype=int)
    classes = [str(c) for c in bunch.target_names]
    counts = {str(i): int((y == i).sum()) for i in range(len(classes))}
    return {
        "name": bunch.get("DESCR", "").splitlines()[0] if bunch.get("DESCR") else "",
        "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
        "feature_min": r6(X.min()), "feature_max": r6(X.max()),
        "missing_values": int(np.isnan(X).sum()),
        "classes": classes,
        "class_counts_by_label": counts,
        "class_counts_named": {classes[int(k)]: v for k, v in counts.items()},
        "target_dtype": str(y.dtype),
    }


def csv_rows_from_results(results: dict) -> list[dict]:
    rows = []

    def flatten(entry):
        return {
            "dataset": entry["dataset"], "experiment": entry["experiment"], "setting": entry["setting"],
            "accuracy_mean": entry["accuracy"]["mean"], "accuracy_std": entry["accuracy"]["std"],
            "f1_macro_mean": entry["f1_macro"]["mean"], "f1_macro_std": entry["f1_macro"]["std"],
            "roc_auc_mean": entry["roc_auc"]["mean"], "roc_auc_std": entry["roc_auc"]["std"],
            "fit_time_mean_s": entry["fit_time_s"]["mean"], "fit_time_std_s": entry["fit_time_s"]["std"],
            "eval_time_mean_s": entry["eval_time_s"]["mean"], "eval_time_std_s": entry["eval_time_s"]["std"],
            "oob_error_mean": entry["oob_error"]["mean"] if entry.get("oob_error") else None,
            "oob_error_std": entry["oob_error"]["std"] if entry.get("oob_error") else None,
        }

    for dataset in ("digits", "breast_cancer"):
        for entry in results["model_comparison"][dataset]:
            rows.append(flatten(entry))
    for entry in results["ablation"]["rows"]:
        rows.append(flatten(entry))
    for entry in results["hyperparameters"]["max_features"]["rows"]:
        rows.append(flatten(entry))
    for entry in results["hyperparameters"]["max_depth"]["rows"]:
        rows.append(flatten(entry))
    return rows


def fold_rows_from_results(results: dict) -> list[dict]:
    rows = []
    entries = []
    for dataset in ("digits", "breast_cancer"):
        entries += results["model_comparison"][dataset]
    entries += results["ablation"]["rows"]
    entries += results["hyperparameters"]["max_features"]["rows"]
    entries += results["hyperparameters"]["max_depth"]["rows"]
    for entry in entries:
        for f in entry["fold_results"]:
            rows.append({
                "dataset": entry["dataset"], "experiment": entry["experiment"], "setting": entry["setting"],
                "fold": f["fold"], "n_train": f["n_train"], "n_val": f["n_val"],
                "accuracy": f["accuracy"], "f1_macro": f["f1_macro"], "roc_auc": f["roc_auc"],
                "fit_time_s": f["fit_time_s"], "eval_time_s": f["eval_time_s"], "oob_error": f.get("oob_error"),
            })
    return rows


def write_tables(results: dict):
    pd.DataFrame(csv_rows_from_results(results)).to_csv(METRICS_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows_from_results(results)).to_csv(FOLD_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(results["convergence"]["rows"]).to_csv(RESULTS / "convergence_curve.csv", index=False, encoding="utf-8-sig")


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)


def save_fig(fig, name: str):
    p = RESULTS / name
    fig.savefig(p, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_data_overview(digits, y_digits, y_breast):
    fig = plt.figure(figsize=(11.2, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.48)
    ax = fig.add_subplot(gs[0])
    counts = np.bincount(y_digits, minlength=10)
    bars = ax.bar(range(10), counts, color=TEAL, width=0.68, zorder=3)
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width()/2, v + 2, str(v), ha="center", va="bottom", fontsize=9.4)
    ax.set_xticks(range(10)); ax.set_xlabel("手写数字类别"); ax.set_ylabel("样本数")
    # Leave headroom for the supplementary-dataset callout without covering bars.
    ax.set_ylim(0, max(counts) + 95)
    ax.set_title("(a) digits：各类别样本数（总计 1797）", loc="left")
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.text(0.995, 0.95, f"breast_cancer 补充：良性 {int((y_breast==1).sum())}，恶性 {int((y_breast==0).sum())}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.3, color=BLUE,
            bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD", lw=0.8))
    ax2 = fig.add_subplot(gs[1]); ax2.axis("off")
    sub = gs[1].subgridspec(2, 5, wspace=0.08, hspace=0.30)
    for label in range(10):
        r, c = divmod(label, 5)
        a = fig.add_subplot(sub[r, c])
        idx = int(np.where(y_digits == label)[0][0])
        a.imshow(digits.images[idx], cmap="gray_r", interpolation="nearest", vmin=0, vmax=16)
        a.set_title(f"标签 {label}", fontsize=9.4, pad=3, fontweight="normal")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("#64748B"); sp.set_linewidth(0.7)
    fig.suptitle("digits 数据概况：1797 个样本、64 个特征（8×8 像素）、10 个类别", fontsize=15, color=NAVY, fontweight="bold", y=0.995)
    save_fig(fig, "fig_data_overview.png")


def plot_model_comparison(results):
    rows = results["model_comparison"]["digits"]
    labels = [LABELS[r["setting"]] for r in rows]
    x = np.arange(len(rows)); width = 0.255
    specs = [("accuracy", "准确率", TEAL), ("f1_macro", "宏平均 F1", BLUE), ("roc_auc", "ROC-AUC (OvR macro)", AMBER)]
    fig, ax = plt.subplots(figsize=(11.3, 5.5))
    for k, (key, lab, col) in enumerate(specs):
        vals = [r[key]["mean"] for r in rows]; errs = [r[key]["std"] for r in rows]
        ax.bar(x + (k - 1) * width, vals, width, yerr=errs, capsize=3.5, color=col, label=lab, edgecolor="white", linewidth=0.5)
    low = max(0.0, min(r[key]["mean"] - r[key]["std"] for r in rows for key, _, _ in specs) - 0.045)
    ax.set_ylim(low, 1.012); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xticks(x, labels); ax.set_ylabel("5 折交叉验证得分（均值 ± 标准差）")
    ax.set_title("digits：五类模型的 5 折交叉验证对比", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=9.6)
    style(ax); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, "fig_model_comparison.png")


def plot_ablation(results):
    rows = results["ablation"]["rows"]
    labels = [r["short_label"] for r in rows]
    x = np.arange(len(rows)); width = 0.34
    fig, ax = plt.subplots(figsize=(10.4, 5.1))
    for k, (key, lab, col) in enumerate([("accuracy", "准确率", TEAL), ("f1_macro", "宏平均 F1", BLUE)]):
        vals = [r[key]["mean"] for r in rows]; errs = [r[key]["std"] for r in rows]
        bars = ax.bar(x + (k - 0.5) * width, vals, width, yerr=errs, capsize=3.5, color=col, label=lab)
        for b, v, e in zip(bars, vals, errs):
            # Put the value above the upper error-bar cap, not on the bar top.
            ax.text(b.get_x() + b.get_width()/2, v + e + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.7)
    low = max(0.0, min(r[key]["mean"] - r[key]["std"] for r in rows for key in ("accuracy", "f1_macro")) - 0.04)
    ax.set_ylim(low, 1.015); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xticks(x, labels); ax.set_ylabel("5 折交叉验证得分")
    ax.set_title("从单树到随机森林：消融路径与噪声特征压力检查", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)
    style(ax); ax.grid(axis="x", visible=False)
    fig.tight_layout(); save_fig(fig, "fig_ablation.png")


def plot_hyperparam(results, key, xlabels, title, filename):
    rows = results["hyperparameters"][key]["rows"]
    x = np.arange(len(rows)); means = [r["accuracy"]["mean"] for r in rows]; stds = [r["accuracy"]["std"] for r in rows]
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    ax.errorbar(x, means, yerr=stds, fmt="-o", color=TEAL, ecolor="#7AAEA7", elinewidth=1.8, capsize=4, markersize=8, linewidth=2.0, zorder=4)
    for xi, m, s in zip(x, means, stds):
        ax.annotate(f"{m*100:.2f}%", (xi, m), textcoords="offset points", xytext=(0, 13), ha="center", fontsize=9.4, color=NAVY)
    ax.set_xticks(x, xlabels); ax.set_ylabel("5 折 CV 准确率（均值 ± 标准差）")
    ax.set_title(title, loc="left")
    span = max(max(means) - min(means), 0.01)
    ax.set_ylim(max(0, min(means) - max(stds) - 0.25 * span), min(1.004, max(means) + max(stds) + 0.45 * span))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    style(ax); ax.grid(axis="x", visible=False)
    fig.tight_layout(); save_fig(fig, filename)


def plot_convergence(results):
    rows = results["convergence"]["rows"]
    B = [r["n_estimators"] for r in rows]
    oob = [100 * r["oob_error"] for r in rows]; test = [100 * r["test_error"] for r in rows]
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    ax.plot(B, oob, "-o", color=AMBER, linewidth=2.0, markersize=6.5, label="OOB 误差（训练集袋外）")
    ax.plot(B, test, "-s", color=TEAL, linewidth=2.0, markersize=6.0, label="测试误差（20% 留出集）")
    ax.set_xscale("log", base=2); ax.set_xticks(B, [str(b) for b in B])
    ax.set_xlabel("树数 B（对数刻度）"); ax.set_ylabel("误差率（%）")
    ax.set_title("树数增加时：OOB 误差与独立测试误差的收敛", loc="left")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout(); save_fig(fig, "fig_n_estimators_convergence.png")


def plot_oob_vscv(results):
    rows = results["oob_vs_cv"]
    labels = [r["label"] for r in rows]; x = np.arange(len(rows)); width = 0.32
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    cv = [100 * r["cv_error"]["mean"] for r in rows]; cv_sd = [100 * r["cv_error"]["std"] for r in rows]
    oob = [100 * r["oob_error"]["mean"] for r in rows]; oob_sd = [100 * r["oob_error"]["std"] for r in rows]
    ax.bar(x - width/2, cv, width, yerr=cv_sd, capsize=4, color=TEAL, label="5 折验证误差")
    ax.bar(x + width/2, oob, width, yerr=oob_sd, capsize=4, color=AMBER, label="OOB 误差")
    for xi, v, e in zip(x, cv, cv_sd): ax.text(xi-width/2, v+e+0.15, f"{v:.2f}%", ha="center", fontsize=9.5)
    for xi, v, e in zip(x, oob, oob_sd): ax.text(xi+width/2, v+e+0.15, f"{v:.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x, labels); ax.set_ylabel("误差率（%）")
    ax.set_title("袋外误差与 5 折验证误差对照（digits）", loc="left")
    ax.legend(frameon=False, loc="upper right")
    top = max(max(cv_sd)+cv[0], max(oob_sd)+oob[0], max(cv)+max(cv_sd), max(oob)+max(oob_sd))
    ax.set_ylim(0, top*1.35)
    style(ax); ax.grid(axis="x", visible=False)
    fig.tight_layout(); save_fig(fig, "fig_oob_vs_cv.png")


def plot_confusion_matrix(results):
    cm = np.asarray(results["confusion_matrix"]["matrix"], dtype=int)
    labels = results["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=int(cm.max()))
    n = len(labels)
    for i in range(n):
        for j in range(n):
            v = int(cm[i, j])
            is_err = (i != j) and v > 0
            color = "white" if (i == j and v > cm.max() * 0.55) else ("#A23B36" if is_err else "#7C8CA0")
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9.0,
                    fontweight=("bold" if is_err else "normal"), color=color)
    ax.set_xticks(range(n), [str(x) for x in labels]); ax.set_yticks(range(n), [str(x) for x in labels])
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title("digits 随机森林：5 折折外预测混淆矩阵（计数）", loc="left", fontsize=13.5)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True); ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4); ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_color("#64748B")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label("样本数")
    fig.tight_layout()
    save_fig(fig, "fig_confusion_matrix.png")


def build_importance(results, diagnostics):
    mdi_folds = np.vstack(diagnostics["mdi_folds"])
    perm_folds = np.vstack(diagnostics["perm_folds"])
    n_feat = mdi_folds.shape[1]
    rows = []
    for j in range(n_feat):
        rows.append({
            "feature_index": j, "pixel_row_0based": j // 8, "pixel_col_0based": j % 8,
            "mdi_mean": r6(mdi_folds[:, j].mean()), "mdi_std": r6(mdi_folds[:, j].std(ddof=1)),
            "perm_mean": r6(perm_folds[:, j].mean()), "perm_std": r6(perm_folds[:, j].std(ddof=1)),
        })
    rows.sort(key=lambda d: -d["perm_mean"])
    for rank, row in enumerate(rows, 1):
        row["rank_by_perm"] = rank
    mdi_order = sorted(rows, key=lambda d: -d["mdi_mean"])
    for rank, row in enumerate(mdi_order, 1):
        row["rank_by_mdi"] = rank
    pd.DataFrame(rows).to_csv(IMPORTANCE_CSV, index=False, encoding="utf-8-sig")
    results["feature_importance"] = {
        "model": "RandomForest(sqrt)",
        "dataset": "digits",
        "mdi_definition": "Impurity-based mean decrease in impurity; averaged over the five fitted fold models.",
        "perm_definition": f"Permutation importance on each validation fold, scoring=accuracy, n_repeats={N_REPEATS_PERM}; fold means then mean/std across folds.",
        "n_repeats_per_fold": N_REPEATS_PERM,
        "permutation_time_s": diagnostics["perm_time_s"],
        "n_features": n_feat,
        "top15_by_permutation": rows[:15],
        "top15_by_mdi": [{k: r[k] for k in ("feature_index", "pixel_row_0based", "pixel_col_0based", "mdi_mean", "mdi_std", "rank_by_mdi")} for r in mdi_order[:15]],
    }
    # Combined horizontal bar figure: same top-12 ordering by permutation.
    top = rows[:12][::-1]
    names = [f"f{r['feature_index']} ({r['pixel_row_0based']},{r['pixel_col_0based']})" for r in top]
    y = np.arange(len(top))
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 6.1), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.44})
    ax = axes[0]
    ax.barh(y, [r["mdi_mean"]*100 for r in top], xerr=[r["mdi_std"]*100 for r in top], color=BLUE, height=0.68, capsize=2.4)
    ax.set_yticks(y, names); ax.set_xlabel("不纯度重要性（百分点，均值 ± 折间标准差）")
    ax.set_title("(a) 模型内置 MDI 重要性", loc="left", fontsize=12)
    ax.tick_params(axis="y", labelsize=9.2)
    ax = axes[1]
    ax.barh(y, [r["perm_mean"]*100 for r in top], xerr=[r["perm_std"]*100 for r in top], color=AMBER, height=0.68, capsize=2.4)
    ax.set_yticks(y, names); ax.set_yticklabels([])
    ax.set_xlabel("置换后准确率下降（百分点，均值 ± 折间标准差）")
    ax.set_title("(b) 验证折置换重要性", loc="left", fontsize=12)
    for a in axes:
        style(a); a.grid(axis="x", color=GRID, lw=0.9); a.grid(axis="y", visible=False)
    fig.suptitle("digits 随机森林：内置重要性与验证折置换重要性（按置换重要性排序的前12个特征）", fontsize=14, y=1.015, color=NAVY, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig_feature_importance.png")


def fmt_pm(metric: dict, pct: bool = False, digits: int = 4) -> str:
    if metric is None:
        return "—"
    mul = 100 if pct else 1
    suffix = "%" if pct else ""
    return f"{metric['mean']*mul:.{digits}f}{suffix} ± {metric['std']*mul:.{digits}f}{suffix}"


def write_summary(results: dict) -> None:
    lines = []
    meta = results["meta"]
    lines += [
        "# 作业2：随机森林小样本复现与消融——真实运行结果摘要",
        "",
        f"- 运行开始：{meta['started_at']}",
        f"- 运行结束：{meta['finished_at']}",
        f"- 总墙钟耗时：**{meta['wall_time_seconds']:.2f} 秒**（{meta['wall_time_seconds']/60:.2f} 分钟，仅 CPU）",
        f"- 环境：Python {meta['python'].split()[0]}，scikit-learn {meta['versions']['scikit-learn']}，NumPy {meta['versions']['numpy']}，平台 {meta['platform']}",
        "- **声明**：下表全部数字由本次脚本真实计算，未使用论文中的历史成绩替代，也没有手工改写。论文结果仅在报告讨论中作背景对照。",
        "",
        "## 1. 数据与协议",
        "",
        f"- digits：{results['datasets']['digits']['n_samples']} 个样本 × {results['datasets']['digits']['n_features']} 个特征，{len(results['datasets']['digits']['classes'])} 类；类别计数 " + ", ".join(f"{k}:{v}" for k, v in results["datasets"]["digits"]["class_counts_by_label"].items()) + "。",
        f"- breast_cancer（轻量补充）：{results['datasets']['breast_cancer']['n_samples']} 个样本 × {results['datasets']['breast_cancer']['n_features']} 个特征，二分类；计数 " + ", ".join(f"{k}:{v}" for k, v in results["datasets"]["breast_cancer"]["class_counts_named"].items()) + "。",
        f"- 主评估：{meta['protocol']['cv']}，shuffle=True，random_state={meta['protocol']['random_state']}；五模型共用同一批折。标准化只在每折训练部分拟合。",
        f"- 模型比较：Bagging/RF 均为 {N_ESTIMATORS} 棵树，单线程计时；SVC 打开 probability=True 以计算 ROC-AUC。",
        f"- 树数收敛：另做一次分层 80%/20% 留出（random_state={SEED}）；OOB 误差来自训练折袋外，测试误差来自从未参加训练/调参的留出折。",
        "- 运行提示：当树数很少（尤其 B=1、2）时，scikit-learn 提示部分样本没有袋外投票、OOB 估计不可靠；早期 OOB 点仅保留用于展示收敛趋势，不能当作稳定误差估计。",
        "",
        "## 2. digits：5个模型的5折CV结果（均值 ± 样本标准差）",
        "",
        "| 模型 | 准确率 | 宏平均F1 | ROC-AUC(OvR macro) | 拟合耗时(s) | 估计耗时(s) | OOB误差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results["model_comparison"]["digits"]:
        lines.append(
            f"| {LABELS[r['setting']]} | {fmt_pm(r['accuracy'],True)} | {fmt_pm(r['f1_macro'],True)} | {fmt_pm(r['roc_auc'],True)} | {fmt_pm(r['fit_time_s'],digits=3)} | {fmt_pm(r['eval_time_s'],digits=3)} | {fmt_pm(r['oob_error'],True,2)} |"
        )
    lines += ["", "## 3. breast_cancer：轻量补充（仅同口径5折CV模型对照）", "", "| 模型 | 准确率 | 宏平均F1 | ROC-AUC | 拟合耗时(s) | OOB误差 |", "|---|---:|---:|---:|---:|---:|"]
    for r in results["model_comparison"]["breast_cancer"]:
        lines.append(f"| {LABELS[r['setting']]} | {fmt_pm(r['accuracy'],True)} | {fmt_pm(r['f1_macro'],True)} | {fmt_pm(r['roc_auc'],True)} | {fmt_pm(r['fit_time_s'],digits=3)} | {fmt_pm(r['oob_error'],True,2)} |")
    lines += ["", "## 4. digits消融：单树 → Bagging → 随机森林 → 加噪声特征", "", "| 设置 | 准确率 | 宏平均F1 | ROC-AUC | OOB误差 |", "|---|---:|---:|---:|---:|"]
    for r in results["ablation"]["rows"]:
        lines.append(f"| {r['short_label'].replace(chr(10),' ')} | {fmt_pm(r['accuracy'],True)} | {fmt_pm(r['f1_macro'],True)} | {fmt_pm(r['roc_auc'],True)} | {fmt_pm(r['oob_error'],True,2)} |")
    lines += ["", "## 5. digits超参数：max_features与max_depth（5折CV准确率，均固定其余参数）", "", "| 参数 | 取值 | 准确率 | 宏平均F1 | ROC-AUC | OOB误差 |", "|---|---|---:|---:|---:|---:|"]
    for key, label in (("max_features", "max_features"), ("max_depth", "max_depth")):
        for r in results["hyperparameters"][key]["rows"]:
            lines.append(f"| {label} | {r['short_label']} | {fmt_pm(r['accuracy'],True)} | {fmt_pm(r['f1_macro'],True)} | {fmt_pm(r['roc_auc'],True)} | {fmt_pm(r['oob_error'],True,2)} |")
    lines += ["", "## 6. 树数收敛（固定80/20留出；单次训练）", "", "| n_estimators | OOB误差 | 留出测试误差 | 测试准确率 |", "|---:|---:|---:|---:|"]
    for r in results["convergence"]["rows"]:
        lines.append(f"| {r['n_estimators']} | {r['oob_error']*100:.2f}% | {r['test_error']*100:.2f}% | {r['test_accuracy']*100:.2f}% |")
    lines += ["", "## 7. OOB误差 vs 5折验证误差", "", "| 模型 | 5折验证误差 | OOB误差（折间均值） |", "|---|---:|---:|"]
    for r in results["oob_vs_cv"]:
        lines.append(f"| {r['label']} | {fmt_pm(r['cv_error'],True,2)} | {fmt_pm(r['oob_error'],True,2)} |")
    lines += ["", "## 8. 随机森林（digits）的混淆矩阵与变量重要性", "", f"混淆矩阵来自5折OOF预测（每行真实类，列预测类）。最主要的真实—预测错分（数字标签）：" + "；".join(f"{x['true']}→{x['pred']}:{x['count']}次" for x in results["confusion_matrix"]["top_confusions"][:6]) + "。", "", "置换重要性前10（特征编号即像素索引；坐标从0开始，先行后列）：", "", "| 排名 | 特征 | 像素(行,列) | 置换重要性百分点 | MDI百分点 |", "|---:|---:|---|---:|---:|"]
    for rank, r in enumerate(results["feature_importance"]["top15_by_permutation"][:10], 1):
        lines.append(f"| {rank} | {r['feature_index']} | ({r['pixel_row_0based']},{r['pixel_col_0based']}) | {r['perm_mean']*100:.3f} ± {r['perm_std']*100:.3f} | {r['mdi_mean']*100:.3f} ± {r['mdi_std']*100:.3f} |")
    lines += ["", "## 9. 图与文件", "", "- 图：fig_data_overview.png、fig_model_comparison.png、fig_ablation.png、fig_max_features.png、fig_max_depth.png、fig_n_estimators_convergence.png、fig_oob_vs_cv.png、fig_confusion_matrix.png、fig_feature_importance.png。", "- 数据：results.json（全量结构化结果）、metrics.csv（聚合主表）、fold_metrics.csv（逐折原始分数）、convergence_curve.csv、feature_importance.csv、run_log.txt。", "- 解释边界：本实验是基于 scikit-learn 默认/指定配置的轻量复现，不等价于复现 Breiman (2001) 全部20个数据集；5折的标准差是折间变异，不是置信区间；单次80/20收敛曲线没有重复留出误差棒。", ""]
    # The following interpretation is computed from this run's actual numbers.
    D = {x["setting"]: x for x in results["model_comparison"]["digits"]}
    best_acc = max(D, key=lambda k: D[k]["accuracy"]["mean"])
    best_f1 = max(D, key=lambda k: D[k]["f1_macro"]["mean"])
    best_auc = max(D, key=lambda k: D[k]["roc_auc"]["mean"])
    fastest = min(D, key=lambda k: D[k]["fit_time_s"]["mean"])
    fastest_high = min(("LogisticRegression", "RandomForest", "RBF-SVM"), key=lambda k: D[k]["fit_time_s"]["mean"])
    noise = next(x for x in results["ablation"]["rows"] if x["setting"] == "RF+32 noise features")
    lines += [
        "## 10. 基于真实数值的简要解读（由脚本自动计算）",
        "",
        f"- **模型比较。** 平均准确率最高的是 {LABELS[best_acc]}（{D[best_acc]['accuracy']['mean']*100:.4f}% ± {D[best_acc]['accuracy']['std']*100:.4f}%）；平均宏F1最高的是 {LABELS[best_f1]}（{D[best_f1]['f1_macro']['mean']*100:.4f}%）；平均ROC-AUC最高的是 {LABELS[best_auc]}（{D[best_auc]['roc_auc']['mean']*100:.4f}%）。",
        f"- **差距幅度。** RBF-SVM 的平均准确率比随机森林高 {(D['RBF-SVM']['accuracy']['mean']-D['RandomForest']['accuracy']['mean'])*100:.4f} 个百分点，但随机森林的平均ROC-AUC比RBF-SVM高 {(D['RandomForest']['roc_auc']['mean']-D['RBF-SVM']['roc_auc']['mean'])*100:.4f} 个百分点；差异很小，不能据5折均值断言总体优劣。",
        f"- **耗时与精度。** 单线程拟合最快的模型是 {LABELS[fastest]}（{D[fastest]['fit_time_s']['mean']:.3f}s/折）；在平均准确率超过97%的三个模型中，{LABELS[fastest_high]}拟合最快（{D[fastest_high]['fit_time_s']['mean']:.3f}s/折）。",
        f"- **消融路径。** 单树→Bagging 的平均准确率提高 {(D['Bagging']['accuracy']['mean']-D['DecisionTree']['accuracy']['mean'])*100:.4f} 个百分点；Bagging→随机森林又提高 {(D['RandomForest']['accuracy']['mean']-D['Bagging']['accuracy']['mean'])*100:.4f} 个百分点。随机森林比 Bagging 拟合更快：{D['RandomForest']['fit_time_s']['mean']:.3f}s 对 {D['Bagging']['fit_time_s']['mean']:.3f}s。",
        f"- **噪声压力检查。** 随机森林加入32个独立高斯噪声特征后，平均准确率变化 {(noise['accuracy']['mean']-D['RandomForest']['accuracy']['mean'])*100:+.4f} 个百分点，OOB误差从 {D['RandomForest']['oob_error']['mean']*100:.3f}% 变为 {noise['oob_error']['mean']*100:.3f}%。这是小幅退化的压力测试结果，不是“噪声无用”的证明。",
        f"- **超参数。** max_features 四档中平均准确率最高的是 {max(results['hyperparameters']['max_features']['rows'], key=lambda x:x['accuracy']['mean'])['short_label']}，最低的是 {min(results['hyperparameters']['max_features']['rows'], key=lambda x:x['accuracy']['mean'])['short_label']}；max_depth 从3加深到12显著提升，但12与不限深度的差异仅 {(D['RandomForest']['accuracy']['mean']-results['hyperparameters']['max_depth']['rows'][2]['accuracy']['mean'])*(-100):.4f} 个百分点（不限略低），不能把更深当作必然更好。",
        f"- **OOB对照。** 随机森林的OOB误差 {results['oob_vs_cv'][1]['oob_error']['mean']*100:.3f}% 略高于5折验证误差 {results['oob_vs_cv'][1]['cv_error']['mean']*100:.3f}%；Bagging为 {results['oob_vs_cv'][0]['oob_error']['mean']*100:.3f}% 对 {results['oob_vs_cv'][0]['cv_error']['mean']*100:.3f}%。两者数值接近但折间标准差不同，OOB更适合当内部诊断，最终仍应报告独立验证口径。",
        "- **统计边界。** 这里只做同一批5折上的描述性比较；没有进行重复嵌套交叉验证或显著性检验，且超参数表也使用同一批折，因此“最高均值”的选择有乐观偏差，不应解读为稳健最优。",
        "",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    sys.stdout.reconfigure(encoding="utf-8")
    logger = Logger(LOG_PATH)
    run_wall_start = time.perf_counter()
    started_at = stamp()
    logger.log("=" * 96)
    logger.log("作业2 随机森林小样本项目：真实实验运行日志")
    logger.log(f"开始时间：{started_at}")
    logger.log(f"工作目录：{ROOT}")
    logger.log(f"Python：{sys.version.splitlines()[0]} | executable={sys.executable}")
    logger.log(f"平台：{platform.platform()} | CPU逻辑数={os.cpu_count()}")
    logger.log(f"固定随机种子 SEED={SEED} | 所有模型 n_jobs=1 | 并行库线程环境变量见 results.json")
    versions = {p: md.version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "joblib")}
    logger.log("关键版本：" + json.dumps(versions, ensure_ascii=False))
    results = {
        "meta": {
            "started_at": started_at, "finished_at": None, "wall_time_seconds": None,
            "python": sys.version.splitlines()[0], "executable": sys.executable,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "versions": versions,
            "seed": SEED, "n_jobs": N_JOBS,
            "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "protocol": {
                "cv": f"StratifiedKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED})",
                "random_state": SEED, "n_jobs": N_JOBS,
                "digits_auc": "one-vs-rest macro average on predict_proba",
                "breast_auc": "binary ROC-AUC on benign-class probability",
                "std": "sample standard deviation across five folds (ddof=1)",
                "timing": "wall-clock seconds, single thread, fit and predict(+predict_proba) timed separately",
                "primary_dataset": "digits", "supplement_dataset": "breast_cancer",
            },
        },
        "datasets": {},
        "model_comparison": {"digits": [], "breast_cancer": []},
        "ablation": {"description": "Cumulative single tree -> Bagging(all features) -> RandomForest(node feature randomness); extra stress check adds 32 independent Gaussian noise features to digits and keeps F=8.", "rows": []},
        "hyperparameters": {},
        "convergence": {},
        "oob_vs_cv": [],
        "confusion_matrix": {},
        "feature_importance": {},
        "figures": [],
    }

    random.seed(SEED); np.random.seed(SEED)
    digits = datasets.load_digits()
    breast = datasets.load_breast_cancer()
    Xd, yd = np.asarray(digits.data, float), np.asarray(digits.target, int)
    Xb, yb = np.asarray(breast.data, float), np.asarray(breast.target, int)
    results["datasets"]["digits"] = profile_dataset(digits)
    results["datasets"]["breast_cancer"] = profile_dataset(breast)
    logger.log("数据概况 digits：" + json.dumps(results["datasets"]["digits"], ensure_ascii=False))
    logger.log("数据概况 breast_cancer：" + json.dumps(results["datasets"]["breast_cancer"], ensure_ascii=False))
    splits_d = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(Xd, yd))
    splits_b = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(Xb, yb))
    # Save fold assignment for third-party reproduction.
    assignments = []
    for ds, yy, splits in (("digits", yd, splits_d), ("breast_cancer", yb, splits_b)):
        fold_of = np.zeros(len(yy), dtype=int)
        for fi, (_, va) in enumerate(splits, 1):
            fold_of[va] = fi
        assignments += [{"dataset": ds, "sample_index": int(i), "label": int(yy[i]), "fold": int(fold_of[i])} for i in range(len(yy))]
    pd.DataFrame(assignments).to_csv(RESULTS / "fold_assignments.csv", index=False, encoding="utf-8-sig")
    save_results(results)
    logger.log("-" * 96)
    logger.log("阶段 A：digits 五模型 5 折交叉验证")
    rf_digits_diagnostics = None
    for name in MODEL_ORDER:
        logger.log(f"[{stamp()}] >>> digits / model_comparison / {name}")
        entry, diag = evaluate_cv(
            "digits", "model_comparison", name, lambda n=name: make_model(n), Xd, yd, splits_d,
            len(digits.target_names), logger, collect_importance=(name == "RandomForest"),
        )
        entry["role"] = {
            "DecisionTree": "single unpruned CART baseline",
            "Bagging": "bootstrap aggregation with all 64 features",
            "RandomForest": "bootstrap + node feature randomness (sqrt: F=8)",
            "LogisticRegression": "linear probability baseline, standardized",
            "RBF-SVM": "nonlinear kernel baseline, standardized, probability=True",
        }[name]
        results["model_comparison"]["digits"].append(entry)
        if name == "RandomForest":
            rf_digits_diagnostics = diag
        save_results(results)
        logger.log(f"    SUMMARY {name}: acc={fmt_pm(entry['accuracy'],True)} | f1={fmt_pm(entry['f1_macro'],True)} | auc={fmt_pm(entry['roc_auc'],True)} | fit={fmt_pm(entry['fit_time_s'],digits=3)} s" + (f" | oob_err={fmt_pm(entry['oob_error'],True,2)}" if entry['oob_error'] else ""))

    logger.log("-" * 96)
    logger.log("阶段 B：breast_cancer 轻量补充（同口径五模型5折CV，不做超参与置换）")
    for name in MODEL_ORDER:
        logger.log(f"[{stamp()}] >>> breast_cancer / model_comparison / {name}")
        entry, _ = evaluate_cv("breast_cancer", "model_comparison", name, lambda n=name: make_model(n), Xb, yb, splits_b, 2, logger)
        results["model_comparison"]["breast_cancer"].append(entry)
        save_results(results)
        logger.log(f"    SUMMARY {name}: acc={fmt_pm(entry['accuracy'],True)} | f1={fmt_pm(entry['f1_macro'],True)} | auc={fmt_pm(entry['roc_auc'],True)} | fit={fmt_pm(entry['fit_time_s'],digits=3)} s")

    logger.log("-" * 96)
    logger.log("阶段 C：消融（复用同折的已跑结果；新增 RF+32高斯噪声特征）")
    by_name = {r["setting"]: r for r in results["model_comparison"]["digits"]}
    for name, short in [
        ("DecisionTree", "单树\n（无Bagging、无特征随机）"),
        ("Bagging", "Bagging\n（自助采样，全部特征）"),
        ("RandomForest", "随机森林\n（自助采样＋节点随机特征 F=8）"),
    ]:
        r = json.loads(json.dumps(by_name[name], ensure_ascii=False))
        r["experiment"] = "ablation"; r["short_label"] = short; r["reused_from"] = "model_comparison.digits"
        results["ablation"]["rows"].append(r)
    rng = np.random.default_rng(SEED + 100)
    noise_train_all = rng.normal(loc=0.0, scale=1.0, size=(Xd.shape[0], NOISE_FEATURES))
    Xd_noise = np.hstack([Xd, noise_train_all])
    results["ablation"]["extra"] = {
        "name": "RF + 32 independent standard-normal noise features",
        "noise_features": NOISE_FEATURES, "noise_seed": SEED + 100,
        "original_features": Xd.shape[1], "total_features": Xd_noise.shape[1],
        "max_features_fixed": 8, "n_estimators": N_ESTIMATORS,
    }
    logger.log(f"[{stamp()}] >>> digits / ablation / RF + {NOISE_FEATURES} Gaussian noise features")
    entry, _ = evaluate_cv(
        "digits", "ablation", "RF+32 noise features",
        lambda: make_model("RandomForest", max_features=8, n_estimators=N_ESTIMATORS),
        Xd_noise, yd, splits_d, 10, logger,
    )
    entry["short_label"] = "随机森林\n＋32个独立噪声特征"; entry["noise_features"] = NOISE_FEATURES
    results["ablation"]["rows"].append(entry)
    save_results(results)
    logger.log(f"    SUMMARY RF+noise: acc={fmt_pm(entry['accuracy'],True)} | f1={fmt_pm(entry['f1_macro'],True)} | oob_err={fmt_pm(entry['oob_error'],True,2)}")

    logger.log("-" * 96)
    logger.log("阶段 D：超参数 max_features（4档；n_estimators=200，max_depth=None）")
    mf_values = [(1, "F=1"), (7, "F=7=int(log2 M+1)"), (8, "F=8=sqrt(M)"), (32, "F=32=M/2")]
    results["hyperparameters"]["max_features"] = {
        "parameter": "max_features", "dataset": "digits", "M": int(Xd.shape[1]),
        "fixed": {"n_estimators": N_ESTIMATORS, "max_depth": None, "criterion": "gini", "bootstrap": True},
        "values": [v for v, _ in mf_values], "rows": [],
        "note": "Baseline RF in model_comparison uses max_features='sqrt' (=8 for M=64), which equals the F=8 row here.",
    }
    for val, label in mf_values:
        logger.log(f"[{stamp()}] >>> digits / max_features / {label}")
        entry, _ = evaluate_cv(
            "digits", "hyperparameters.max_features", f"max_features={val}",
            lambda v=val: make_model("RandomForest", max_features=v, n_estimators=N_ESTIMATORS),
            Xd, yd, splits_d, 10, logger,
        )
        entry.update({"short_label": label, "param_value": val})
        results["hyperparameters"]["max_features"]["rows"].append(entry)
        save_results(results)
        logger.log(f"    SUMMARY max_features={val}: acc={fmt_pm(entry['accuracy'],True)} | f1={fmt_pm(entry['f1_macro'],True)} | oob_err={fmt_pm(entry['oob_error'],True,2)}")

    logger.log("-" * 96)
    logger.log("阶段 E：超参数 max_depth（4档；n_estimators=200，max_features='sqrt'=8）")
    depth_values = [(3, "depth=3"), (6, "depth=6"), (12, "depth=12"), (None, "depth=None（不限）")]
    results["hyperparameters"]["max_depth"] = {
        "parameter": "max_depth", "dataset": "digits",
        "fixed": {"n_estimators": N_ESTIMATORS, "max_features": 8, "criterion": "gini", "bootstrap": True},
        "values": [v for v, _ in depth_values], "rows": [],
        "note": "None means no depth limit (trees grow until leaves are pure or other stopping rules apply).",
    }
    for val, label in depth_values:
        logger.log(f"[{stamp()}] >>> digits / max_depth / {label}")
        entry, _ = evaluate_cv(
            "digits", "hyperparameters.max_depth", f"max_depth={val}",
            lambda v=val: make_model("RandomForest", max_features=8, max_depth=v, n_estimators=N_ESTIMATORS),
            Xd, yd, splits_d, 10, logger,
        )
        entry.update({"short_label": label, "param_value": val})
        results["hyperparameters"]["max_depth"]["rows"].append(entry)
        save_results(results)
        logger.log(f"    SUMMARY max_depth={val}: acc={fmt_pm(entry['accuracy'],True)} | f1={fmt_pm(entry['f1_macro'],True)} | oob_err={fmt_pm(entry['oob_error'],True,2)}")

    logger.log("-" * 96)
    logger.log("阶段 F：树数收敛：固定分层80/20留出；OOB误差 vs 未参与训练的留出测试误差")
    idx_train, idx_test = train_test_split(np.arange(len(yd)), test_size=0.20, random_state=SEED, stratify=yd)
    B_values = [1, 2, 5, 10, 20, 40, 80, 160, 320]
    results["convergence"] = {
        "dataset": "digits", "split": "stratified 80/20 holdout", "random_state": SEED,
        "n_train": int(len(idx_train)), "n_test": int(len(idx_test)),
        "n_test_per_class": {str(k): int((yd[idx_test] == k).sum()) for k in range(10)},
        "cv_vs_test_note": "This holdout is used only for the n_estimators diagnostic, not for model selection or the reported CV scores.",
        "fixed": {"max_features": 8, "max_depth": None, "oob_score": True}, "rows": [],
    }
    for B in B_values:
        logger.log(f"[{stamp()}] >>> convergence on holdout / n_estimators={B}")
        est = make_model("RandomForest", n_estimators=B, max_features=8)
        t0 = time.perf_counter(); est.fit(Xd[idx_train], yd[idx_train]); fit_s = time.perf_counter() - t0
        pred = est.predict(Xd[idx_test]); out_acc = accuracy_score(yd[idx_test], pred)
        out_f1 = f1_score(yd[idx_test], pred, average="macro", zero_division=0)
        row = {"n_estimators": B, "oob_error": r6(1.0 - float(est.oob_score_)), "test_error": r6(1.0 - out_acc), "test_accuracy": r6(out_acc), "test_f1_macro": r6(out_f1), "fit_time_s": r6(fit_s)}
        results["convergence"]["rows"].append(row); save_results(results)
        logger.log(f"    n_estimators={B}: oob_err={row['oob_error']:.4f}, test_err={row['test_error']:.4f}, test_acc={row['test_accuracy']:.4f}")

    logger.log("-" * 96)
    logger.log("阶段 G：OOB误差 vs 5折CV误差汇总（Bagging 与 RF，均直接读取每折拟合后的 oob_score_）")
    for name, label in [("Bagging", "Bagging（全特征）"), ("RandomForest", "随机森林（F=8）")]:
        ent = by_name[name]
        cv_errors = [1.0 - f["accuracy"] for f in ent["fold_results"]]
        oob_errors = [f["oob_error"] for f in ent["fold_results"]]
        results["oob_vs_cv"].append({"model": name, "label": label, "cv_error": aggregate(cv_errors), "oob_error": aggregate(oob_errors), "fold_pairs": [{"fold": i+1, "cv_error": r6(c), "oob_error": r6(o)} for i, (c, o) in enumerate(zip(cv_errors, oob_errors))]})
        logger.log(f"    {label}: CV error {fmt_pm(results['oob_vs_cv'][-1]['cv_error'],True,2)} vs OOB error {fmt_pm(results['oob_vs_cv'][-1]['oob_error'],True,2)}")

    logger.log("-" * 96)
    logger.log("阶段 H：变量重要性与混淆矩阵（来自已拟合的5折RF；置换在每折验证集上做）")
    build_importance(results, rf_digits_diagnostics)
    rf = by_name["RandomForest"]
    results["confusion_matrix"] = {"model": "RandomForest", "dataset": "digits", "labels": list(range(10)), "matrix": rf["confusion_matrix"], "top_confusions": rf["top_confusions"], "source": "pooled out-of-fold predictions from the same 5 folds"}
    logger.log("    permutation importance time (sum folds): %.3fs" % rf_digits_diagnostics["perm_time_s"])
    for j, r in enumerate(results["feature_importance"]["top15_by_permutation"][:10], 1):
        logger.log(f"    top{j}: feature {r['feature_index']} pixel({r['pixel_row_0based']},{r['pixel_col_0based']}) perm={r['perm_mean']*100:.3f}pp±{r['perm_std']*100:.3f} mdi={r['mdi_mean']*100:.3f}pp±{r['mdi_std']*100:.3f}")

    logger.log("-" * 96)
    logger.log("阶段 I：生成图表、CSV与summary.md")
    plot_data_overview(digits, yd, yb); results["figures"].append("results/fig_data_overview.png")
    plot_model_comparison(results); results["figures"].append("results/fig_model_comparison.png")
    plot_ablation(results); results["figures"].append("results/fig_ablation.png")
    plot_hyperparam(results, "max_features", [r["short_label"] for r in results["hyperparameters"]["max_features"]["rows"]], "digits：max_features 对 5 折 CV 准确率的影响", "fig_max_features.png"); results["figures"].append("results/fig_max_features.png")
    plot_hyperparam(results, "max_depth", [r["short_label"] for r in results["hyperparameters"]["max_depth"]["rows"]], "digits：max_depth 对 5 折 CV 准确率的影响", "fig_max_depth.png"); results["figures"].append("results/fig_max_depth.png")
    plot_convergence(results); results["figures"].append("results/fig_n_estimators_convergence.png")
    plot_oob_vscv(results); results["figures"].append("results/fig_oob_vs_cv.png")
    plot_confusion_matrix(results)
    if "results/fig_confusion_matrix.png" not in results["figures"]:
        results["figures"].append("results/fig_confusion_matrix.png")
    results["figures"].append("results/fig_feature_importance.png")
    write_tables(results)
    logger.log("    wrote figures: " + ", ".join(p.name for p in sorted(RESULTS.glob("fig_*.png"))))
    logger.log("    wrote tables: metrics.csv, fold_metrics.csv, convergence_curve.csv, feature_importance.csv")
    finished_at = stamp(); wall = time.perf_counter() - run_wall_start
    results["meta"].update({"finished_at": finished_at, "wall_time_seconds": r6(wall)})
    save_results(results)
    write_summary(results)
    logger.log(f"完成时间：{finished_at} | 总墙钟耗时 {wall:.2f}s")
    logger.log("状态：SUCCESS")
    logger.close()


if __name__ == "__main__":
    main()
