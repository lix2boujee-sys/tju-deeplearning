"""在相同样本上比较 RBF-SVM 与单隐层 MLP，保存每张图的预测和计时原始值。"""
import argparse
import csv
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

SEED = 42
FOLD_SEED = 2026
MODELS = ("SVM", "MLP")
FRACTIONS = (0.25, 0.50, 1.0)


def new_model(name):
    if name == "SVM":
        return SVC(kernel="rbf", C=1.0, gamma="scale")
    return MLPClassifier(hidden_layer_sizes=(64,), activation="relu", solver="adam",
                         batch_size=64, learning_rate_init=0.001, alpha=0.0001,
                         max_iter=600, tol=0.0001, n_iter_no_change=10,
                         early_stopping=False, random_state=SEED)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def scores(truth, pred):
    return dict(correct=int((truth == pred).sum()), accuracy=accuracy_score(truth, pred),
                macro_f1=f1_score(truth, pred, average="macro"))


def paired(truth, svm, mlp):
    """在同一张图上对齐两个模型，区分两者都错但答案不同的情形。"""
    a, b = svm == truth, mlp == truth
    agree = svm == mlp
    return dict(both_correct=int((a & b).sum()), svm_only_correct=int((a & ~b).sum()),
                mlp_only_correct=int((~a & b).sum()), both_wrong=int((~a & ~b).sum()),
                disagree=int((~agree).sum()), agree_wrong=int((agree & ~a).sum()),
                accepted=int(agree.sum()), accepted_accuracy=float(a[agree].mean()))


def compare_folds(X, y, train, out):
    # 在开发集内部做配对比较，每折验证图像不变，较小训练子集包含在较大子集中。
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED)
    rows, detail = [], []
    for i, (t, v) in enumerate(cv.split(X[train], y[train]), 1):
        fit, val = train[t], train[v]
        assert not np.intersect1d(fit, val).size
        half, _ = train_test_split(fit, train_size=0.5, stratify=y[fit], random_state=SEED+i)
        quarter, _ = train_test_split(half, train_size=0.5, stratify=y[half], random_state=SEED+i)
        for frac, sub in zip(FRACTIONS, (quarter, half, fit)):
            pred = {}
            for name in MODELS:
                model = new_model(name).fit(X[sub], y[sub])
                pred[name] = model.predict(X[val])
                rows.append(dict(fold=i, fraction=frac, train_n=len(sub), valid_n=len(val),
                                 model=name, **scores(y[val], pred[name])))
            for idx, a, b in zip(val, pred["SVM"], pred["MLP"]):
                detail.append(dict(fold=i, fraction=frac, sample_id=idx, truth=y[idx], SVM=a, MLP=b))
        print(f"第 {i} 折完成，验证集 {len(val)} 张", flush=True)
    save_csv(out/"folds.csv", rows)
    save_csv(out/"validation_predictions.csv", detail)
    summary = {}
    for frac in FRACTIONS:
        summary[str(frac)] = {}
        for name in MODELS:
            values = [r["accuracy"] for r in rows if r["model"] == name and r["fraction"] == frac]
            summary[str(frac)][name] = dict(mean=statistics.mean(values), sd=statistics.stdev(values))
    return summary


def final_comparison(X, y, train, test, out):
    X_train, y_train, X_test = X[train], y[train], X[test]
    # 每次重新构造模型，交替执行顺序。五次训练只用于计时，最终使用第 5 次的模型。
    models, timings, pred, result = {}, [], {}, {}
    for repeat in range(1, 6):
        for name in (MODELS if repeat % 2 else MODELS[::-1]):
            model = new_model(name)
            start = perf_counter()
            model.fit(X_train, y_train)
            elapsed = (perf_counter() - start) * 1000
            timings.append(dict(repeat=repeat, model=name, fit_ms=elapsed))
            models[name] = model
    save_csv(out/"timing.csv", timings)
    for name, model in models.items():
        pred[name] = model.predict(X_test)
        matrix = confusion_matrix(y[test], pred[name], labels=range(10))
        result[name] = dict(**scores(y[test], pred[name]), confusion=matrix.tolist(),
                            median_fit_ms=statistics.median(r["fit_ms"] for r in timings if r["model"] == name))
    result["SVM"]["support_vectors"] = int(len(models["SVM"].support_))
    result["MLP"]["epochs"] = int(models["MLP"].n_iter_)
    result["paired"] = paired(y[test], pred["SVM"], pred["MLP"])
    save_csv(out/"test_predictions.csv", [
        dict(sample_id=idx, truth=y[idx], SVM=a, MLP=b)
        for idx, a, b in sorted(zip(test, pred["SVM"], pred["MLP"]))])
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    digits = load_digits()
    X, y = digits.data / 16., digits.target
    assert np.isfinite(X).all() and X.min() == 0 and X.max() == 1
    assert len(np.unique(X, axis=0)) == len(y)
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    assert not np.intersect1d(train, test).size
    result = dict(train_n=len(train), test_n=len(test), split_seed=SEED, fold_seed=FOLD_SEED,
                  class_counts=np.bincount(y).tolist(), test_counts=np.bincount(y[test]).tolist(),
                  environment=dict(python=platform.python_version(), system=platform.platform(),
                                   sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__))
    with threadpool_limits(limits=1):
        result["cv"] = compare_folds(X, y, train, out)
        result["test"] = final_comparison(X, y, train, test, out)
    (out/"summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in MODELS:
        row = result["test"][name]
        print(f"{name}: {row['correct']}/{len(test)}, accuracy={row['accuracy']:.2%}, "
              f"macro-F1={row['macro_f1']:.4f}, median fit={row['median_fit_ms']:.2f} ms")
    print(result["test"]["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"results")
    run(parser.parse_args().out)
