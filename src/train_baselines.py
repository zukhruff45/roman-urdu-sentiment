"""Classical baselines for Roman Urdu sentiment classification.

Grid: 2 preprocessing levels x 3 feature sets x 3 classifiers = 18 configs.
Each config is scored with stratified 5-fold cross-validation (macro-F1) on
the training split only. The best config is then retrained on the full
training split and evaluated once on the held-out test split.

Usage:
    python -m src.train_baselines
Outputs go to results/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.data import SEED, load, split
from src.preprocess import PREPROCESSORS

RESULTS = Path(__file__).resolve().parent.parent / "results"
LABELS = ["negative", "neutral", "positive"]


def make_features(name: str):
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                           sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                           sublinear_tf=True)
    return {
        "word 1-2gram": word,
        "char 2-5gram": char,
        "word+char": FeatureUnion([("word", word), ("char", char)]),
    }[name]


def make_model(name: str):
    return {
        "LogisticRegression": LogisticRegression(max_iter=3000, C=4.0,
                                                 class_weight="balanced"),
        "LinearSVC": LinearSVC(C=0.5, class_weight="balanced"),
        "ComplementNB": ComplementNB(alpha=0.5),
    }[name]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load()
    train, test = split(df)
    print(f"Clean dataset: {len(df)} rows | train {len(train)} | test {len(test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for prep_name, prep in PREPROCESSORS.items():
        x_train = train["text"].map(prep)
        for feat_name in ["word 1-2gram", "char 2-5gram", "word+char"]:
            for model_name in ["LogisticRegression", "LinearSVC", "ComplementNB"]:
                pipe = Pipeline([("features", make_features(feat_name)),
                                 ("clf", make_model(model_name))])
                t0 = time.time()
                scores = cross_val_score(pipe, x_train, train["label"], cv=cv,
                                         scoring="f1_macro", n_jobs=-1)
                rows.append({
                    "preprocessing": prep_name,
                    "features": feat_name,
                    "model": model_name,
                    "cv_macro_f1_mean": scores.mean(),
                    "cv_macro_f1_std": scores.std(),
                    "seconds": time.time() - t0,
                })
                print(f"{prep_name:10s} | {feat_name:12s} | {model_name:18s} | "
                      f"macro-F1 {scores.mean():.4f} +/- {scores.std():.4f}")

    cv_df = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False)
    cv_df.to_csv(RESULTS / "cv_results.csv", index=False)

    # ---- Final evaluation of the best config on the untouched test split ----
    best = cv_df.iloc[0]
    prep = PREPROCESSORS[best["preprocessing"]]
    pipe = Pipeline([("features", make_features(best["features"])),
                     ("clf", make_model(best["model"]))])
    pipe.fit(train["text"].map(prep), train["label"])
    pred = pipe.predict(test["text"].map(prep))

    test_metrics = {
        "best_config": {k: best[k] for k in ["preprocessing", "features", "model"]},
        "test_accuracy": accuracy_score(test["label"], pred),
        "test_macro_f1": f1_score(test["label"], pred, average="macro"),
        "per_class": classification_report(test["label"], pred, labels=LABELS,
                                           output_dict=True, zero_division=0),
        "n_train": len(train),
        "n_test": len(test),
        "label_distribution": df["label"].value_counts().to_dict(),
        "n_raw_rows": int(df.attrs["n_raw"]),
    }
    (RESULTS / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(test["label"], pred, labels=LABELS,
                                            normalize="true", values_format=".2f",
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Best baseline - test set (row-normalised)")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)

    # Normalisation ablation chart
    pivot = cv_df.pivot_table(index=["features", "model"], columns="preprocessing",
                              values="cv_macro_f1_mean")
    ax = pivot.plot.barh(figsize=(7, 5))
    ax.set_xlabel("5-fold CV macro-F1")
    ax.set_xlim(max(0.0, np.floor(pivot.values.min() * 20) / 20 - 0.05), None)
    ax.set_title("Effect of spelling normalisation")
    plt.tight_layout()
    plt.savefig(RESULTS / "normalisation_ablation.png", dpi=150)

    # Error analysis sample: misclassified test examples
    errors = test.assign(predicted=pred)
    errors = errors[errors["label"] != errors["predicted"]]
    errors.sample(min(100, len(errors)), random_state=SEED).to_csv(
        RESULTS / "error_samples.csv", index=False)

    write_markdown(cv_df, test_metrics)
    print("\nBest:", test_metrics["best_config"])
    print(f"Test accuracy {test_metrics['test_accuracy']:.4f} | "
          f"test macro-F1 {test_metrics['test_macro_f1']:.4f}")


def write_markdown(cv_df: pd.DataFrame, m: dict) -> None:
    lines = ["# Baseline results", "",
             "Generated by `python -m src.train_baselines`.", "",
             "## 5-fold cross-validation on the training split (macro-F1)", "",
             "| Preprocessing | Features | Model | Macro-F1 (mean ± std) |",
             "|---|---|---|---|"]
    for _, r in cv_df.iterrows():
        lines.append(f"| {r.preprocessing} | {r.features} | {r.model} | "
                     f"{r.cv_macro_f1_mean:.4f} ± {r.cv_macro_f1_std:.4f} |")
    b = m["best_config"]
    lines += ["", "## Held-out test split (best config)", "",
              f"Best config: **{b['preprocessing']} + {b['features']} + {b['model']}**", "",
              f"- Test accuracy: **{m['test_accuracy']:.4f}**",
              f"- Test macro-F1: **{m['test_macro_f1']:.4f}**", "",
              "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for lab in LABELS:
        c = m["per_class"][lab]
        lines.append(f"| {lab} | {c['precision']:.3f} | {c['recall']:.3f} | "
                     f"{c['f1-score']:.3f} | {int(c['support'])} |")
    lines += ["", "![Confusion matrix](confusion_matrix.png)", "",
              "![Normalisation ablation](normalisation_ablation.png)", ""]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
