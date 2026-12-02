"""Leave-one-fold-out evaluation on the 5 official ESC-50 folds.

For each held-out fold: standardise + L2 logistic regression, with C chosen by an
inner leave-one-fold-out search on the 4 training folds only. The held-out fold is
never used for fitting or tuning. A final model is then trained on all 2,000 clips
and exported as plain arrays (npz), not a pickle.

Usage: python scripts/evaluate_folds.py [--emb data/embeddings.npz]
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from esc50.classifier import export_linear_model  # noqa: E402

C_GRID = [0.001, 0.01, 0.1, 1.0]


def make_search():
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return GridSearchCV(pipe, {"logisticregression__C": C_GRID}, cv=LeaveOneGroupOut(), n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="data/embeddings.npz")
    args = ap.parse_args()
    d = np.load(args.emb, allow_pickle=True)
    X, y, fold, cats = d["X"], d["target"].astype(int), d["fold"].astype(int), d["category"]
    labels = [str(c) for c in np.array(sorted(set(zip(y, cats))))[:, 1]]
    t0 = time.time()

    oof = np.zeros_like(y)
    per_fold = []
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        search = make_search().fit(X[tr], y[tr], groups=fold[tr])
        oof[te] = search.predict(X[te])
        acc = accuracy_score(y[te], oof[te])
        per_fold.append({"fold": int(k), "accuracy": round(float(acc), 4),
                         "chosen_C": search.best_params_["logisticregression__C"]})
        print(per_fold[-1], flush=True)

    accs = np.array([p["accuracy"] for p in per_fold])
    res = {
        "features": "YAMNet (frozen, TF-Hub google/yamnet/1) 1024-d frame embeddings, mean+max pooled to 2048-d",
        "classifier": "StandardScaler + L2 logistic regression (C tuned by inner leave-one-fold-out on training folds)",
        "protocol": "official ESC-50 5-fold cross-validation (leave one fold out)",
        "per_fold": per_fold,
        "mean_accuracy": round(float(accs.mean()), 4),
        "std_accuracy": round(float(accs.std(ddof=1)), 4),
        "oof_macro_f1": round(float(f1_score(y, oof, average="macro")), 4),
        "n_clips": int(len(y)), "n_classes": int(len(labels)),
        "runtime_s": round(time.time() - t0, 1),
    }

    rep = classification_report(y, oof, target_names=labels, output_dict=True, zero_division=0)
    per_class = sorted(((c, round(rep[c]["f1-score"], 3)) for c in labels), key=lambda t: t[1])
    res["hardest_classes_f1"] = per_class[:5]
    res["easiest_classes_f1"] = per_class[-5:]
    os.makedirs("results", exist_ok=True)
    with open("results/cv_results.json", "w") as f:
        json.dump(res, f, indent=1)
    with open("results/per_class_report.txt", "w") as f:
        f.write(classification_report(y, oof, target_names=labels, digits=3, zero_division=0))

    cm = confusion_matrix(y, oof)
    fig, ax = plt.subplots(figsize=(12, 11))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(50), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(50), labels, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"ESC-50 out-of-fold confusion matrix (5-fold CV, accuracy {accs.mean():.1%})")
    fig.tight_layout()
    os.makedirs("docs/figures", exist_ok=True)
    fig.savefig("docs/figures/confusion_matrix_5fold.png", dpi=130)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar([f"Fold {p['fold']}" for p in per_fold], accs * 100, color="#1f6feb")
    ax.axhline(accs.mean() * 100, color="black", ls="--", lw=1, label=f"Mean {accs.mean():.1%}")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Held-out accuracy (%)")
    ax.legend(frameon=False)
    ax.set_title("Accuracy per official fold")
    fig.tight_layout()
    fig.savefig("docs/figures/fold_accuracy.png", dpi=150)

    # Final model on all folds, C = the value chosen most often
    cs = [p["chosen_C"] for p in per_fold]
    c_final = max(set(cs), key=cs.count)
    final = make_pipeline(StandardScaler(), LogisticRegression(C=c_final, max_iter=3000)).fit(X, y)
    export_linear_model(final, labels, "models/yamnet_logreg.npz")
    res["final_model"] = {"C": c_final, "path": "models/yamnet_logreg.npz",
                          "note": "trained on all 2,000 clips; its accuracy is the CV estimate above, not a new test score"}
    with open("results/cv_results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
