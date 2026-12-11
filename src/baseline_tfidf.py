"""Baseline: TF-IDF (caracteres + palabras) + regresión logística.

Validación: StratifiedGroupKFold por prompt_id (los prompts del test no están en train).
Uso:  python src/baseline_tfidf.py [--folds 5] [--submit]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_test, load_train, write_submission  # noqa: E402


def build_model() -> Pipeline:
    features = ColumnTransformer(
        [
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=3,
                                     sublinear_tf=True, max_features=200_000), "text"),
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     lowercase=False, max_features=100_000), "text"),
        ]
    )
    clf = LogisticRegression(C=10, max_iter=2000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--submit", action="store_true", help="entrena con todo train y escribe submission.parquet")
    args = ap.parse_args()

    train = load_train()
    y, groups = train["model"].to_numpy(), train["prompt_id"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)

    oof = np.empty(len(train), dtype=object)
    scores = []
    for k, (tr, va) in enumerate(cv.split(train, y, groups)):
        model = build_model().fit(train.iloc[tr], y[tr])
        oof[va] = model.predict(train.iloc[va])
        scores.append(balanced_accuracy_score(y[va], oof[va]))
        print(f"fold {k}: balanced_acc = {scores[-1]:.4f}", flush=True)

    result = {
        "model": "tfidf_char15_word12_logreg",
        "fold_scores": [round(s, 4) for s in scores],
        "mean": round(float(np.mean(scores)), 4),
        "oof_balanced_accuracy": round(float(balanced_accuracy_score(y, oof)), 4),
    }
    print(json.dumps(result, indent=2))
    out = ROOT / "reports" / "baseline_tfidf.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.submit:
        final = build_model().fit(train, y)
        test = load_test()
        sub = write_submission(test["id"], final.predict(test), set(y))
        print(f"submission.parquet escrito: {sub.shape}")


if __name__ == "__main__":
    main()
