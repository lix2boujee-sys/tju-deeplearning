"""从逐图预测重算指标，生成报告插图与分歧复核统计。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from experiment import paired, save_csv, MODELS, FRACTIONS

INK, BLUE, TEAL, RED = "#1B2D42", "#22558E", "#007866", "#AC4419"
PALETTE = (BLUE, TEAL)
fonts = {f.name for f in font_manager.fontManager.ttflist}
cjk = next((f for f in ["Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC",
                        "SimHei", "Arial Unicode MS"] if f in fonts), None)
plt.rcParams.update({"font.family": ["DejaVu Sans"] + ([cjk] if cjk else []),
                     "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold"})
gray = colors.LinearSegmentedColormap.from_list("ink", ["#F1F4F7", "#152940"])


def label(zh, en):
    return zh if cjk else en


def export(fig, path):
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def predictions(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def array(rows):
    return np.array([[int(r[k]) for k in ("sample_id", "truth", "SVM", "MLP")] for r in rows])


def verify(data, out, summary):
    train, test = train_test_split(np.arange(len(data.target)), test_size=0.2,
                                   stratify=data.target, random_state=summary["split_seed"])
    cases = array(predictions(out/"test_predictions.csv"))
    assert np.array_equal(np.sort(cases[:, 0]), np.sort(test))
    assert np.array_equal(cases[:, 1], data.target[cases[:, 0]])
    for i, m in enumerate(MODELS):
        truth, guess = cases[:, 1], cases[:, i+2]
        score = summary["test"][m]
        assert np.array_equal(confusion_matrix(truth, guess), score["confusion"])
        assert np.sum(truth == guess) == score["correct"]
        assert np.isclose(f1_score(truth, guess, average="macro"), score["macro_f1"])
    validation = predictions(out/"validation_predictions.csv")
    folds = predictions(out/"folds.csv")
    for fraction in FRACTIONS:
        subset = [r for r in validation if float(r["fraction"]) == fraction]
        oof = array(subset)
        assert np.array_equal(np.sort(oof[:, 0]), np.sort(train))
        assert np.array_equal(oof[:, 1], data.target[oof[:, 0]])
        for row in folds:
            if float(row["fraction"]) == fraction:
                group = [r for r in subset if r["fold"] == row["fold"]]
                hits = sum(r["truth"] == r[row["model"]] for r in group)
                assert len(group) == int(row["valid_n"]) and hits == int(row["correct"])
                assert np.isclose(hits/len(group), float(row["accuracy"]))
    reviews = [dict(split=split, n=len(rows), **paired(*rows[:, 1:].T))
               for split, rows in [("train_oof_full", oof), ("test", cases)]]
    save_csv(out/"review.csv", reviews)
    return train, cases, folds


def examples(data, train, folder):
    fig, axes = plt.subplots(2, 10, figsize=(9.4, 1.86))
    fig.subplots_adjust(wspace=0.09, hspace=0.09, left=0, right=1, bottom=0, top=1)
    for number in range(10):
        indices = np.sort(train[data.target[train] == number])[:2]
        for ax, idx in zip(axes[:, number], indices):
            ax.imshow(data.images[idx], cmap=gray, vmin=0, vmax=16, interpolation="nearest")
            ax.axis("off")
    export(fig, folder/"samples.png")


def learning(folds, folder):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.15), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(wspace=0.33, left=0.075, right=0.97, bottom=0.17, top=0.84)
    x = np.array([25, 50, 100])
    hits = {}
    for model, color, marker, off in zip(MODELS, PALETTE, ["o", "s"], [10, -15]):
        vals = [100*np.mean([float(r["accuracy"]) for r in folds if r["model"] == model
                             and float(r["fraction"]) == frac]) for frac in FRACTIONS]
        hits[model] = np.array([int(r["correct"]) for r in folds if r["model"] == model
                                and float(r["fraction"]) == 1.])
        ax.plot(x, vals, color=color, label=model, marker=marker, lw=2.25, ms=7)
        for a, b in zip(x, vals):
            ax.annotate(f"{b:.2f}", (a, b), xytext=(0, off), textcoords="offset points",
                        ha="center", color=color, weight="bold", fontsize=11)
    ax.set(ylim=(94.8, 99.1), xlim=(16, 110), yticks=range(95,100), xticks=x,
           xticklabels=["25%", "50%", "100%"])
    ax.set_title(label("各训练比例的五折平均准确率（%）", "Mean accuracy by training fraction (%)"), pad=12)
    ax.legend(frameon=False, ncol=2, loc="lower right", handlelength=1.5, borderaxespad=0.1)
    diff = hits["SVM"] - hits["MLP"]
    y = np.arange(5)
    bx.barh(y, diff, height=.45, color=BLUE)
    bx.set_title(label("每折多认对的张数（SVM 减 MLP）", "Extra correct predictions (SVM − MLP)"), pad=12)
    bx.set(yticks=y, yticklabels=[label(f"第 {i} 折", f"Fold {i}") for i in range(1,6)],
           xlim=(min(0, diff.min()-1), diff.max()+.95), xticks=range(0, diff.max()+1, 2))
    bx.invert_yaxis()
    for k, val in enumerate(diff):
        bx.text(val+.15, k, str(val), va="center", color=BLUE, weight="bold")
    for a, direction in [(ax,"y"), (bx,"x")]:
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
        a.grid(axis=direction, color="#DCE3EA", lw=0.8)
    export(fig, folder/"learning.png")


def matrices(summary, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.55))
    fig.subplots_adjust(wspace=0.28, bottom=0.10, top=0.94, left=.065, right=.99)
    for ax, model, color in zip(axes, MODELS, PALETTE):
        mat = np.array(summary["test"][model]["confusion"])
        ax.set(xlim=(-.5, 9.5), ylim=(9.5, -.5), aspect="equal", xticks=range(10), yticks=range(10),
               xlabel=label("预测数字", "Predicted"), ylabel=label("真实数字", "True"))
        ax.tick_params(length=0, pad=4)
        ax.spines[:].set_visible(False)
        ax.set_title(model, color=color, pad=8, fontsize=14)
        for (i, j), n in np.ndenumerate(mat):
            bg = color if i == j else ("#F9D5B6" if n else "#EFF3F7")
            ax.add_patch(plt.Rectangle((j-.5,i-.5), 1, 1, fc=bg, ec="white", lw=1))
            if n:
                ax.text(j, i, str(n), va="center", ha="center", weight="bold",
                        color="white" if i == j else RED, size=11)
    export(fig, folder/"confusion.png")


def errors(data, cases, folder):
    failed = cases[(cases[:, 1] != cases[:, 2]) | (cases[:, 1] != cases[:, 3])]
    n = len(failed)
    fig = plt.figure(figsize=(9.6, 2.65))
    grid = fig.add_gridspec(1, n+1, left=0.01, right=.99, top=1, bottom=.55,
                            width_ratios=[1.20]+[1]*n, wspace=.13)
    for i, (idx, truth, a, b) in enumerate(failed, 1):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(data.images[idx], cmap=gray, interpolation="nearest", vmin=0, vmax=16)
        ax.axis("off")
        center = (ax.get_position().x0 + ax.get_position().x1)/2
        for j, val in enumerate([f"#{idx}", truth, a, b]):
            wrong = j > 1 and val != truth
            fig.text(center, .464-j*.132, str(val), size=12 if j else 10.5, ha="center", va="center",
                     color=RED if wrong else INK, weight="bold" if wrong or j==1 else "normal")
    for j, name in enumerate([label("样本编号", "Sample ID"), label("真实数字", "True"), "SVM", "MLP"]):
        fig.text(.130, .464-j*.132, name, size=11.5, ha="right", va="center",
                 color=[INK,INK,BLUE,TEAL][j], weight="bold")
    export(fig, folder/"errors.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"results")
    out = parser.parse_args().out
    data = load_digits()
    summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    train, cases, folds = verify(data, out, summary)
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    examples(data, train, folder)
    learning(folds, folder)
    matrices(summary, folder)
    errors(data, cases, folder)
    print("预测记录与标签、汇总指标一致，图片保存在", folder)
