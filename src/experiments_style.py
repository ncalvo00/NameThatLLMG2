"""Compara combinaciones de rasgos y clasificadores con StratifiedGroupKFold por prompt_id.

Uso: python src/experiments_style.py [--folds 5]
Escribe reports/experiments_style.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_train  # noqa: E402
from features import style_features  # noqa: E402


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    train = load_train()
    y = train["model"].to_numpy()
    classes = np.array(sorted(set(y)))
    S = style_features(train["text"]).to_numpy(dtype=float)
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)

    scores: dict[str, list[float]] = {}

    def log(name, yv, pred):
        scores.setdefault(name, []).append(balanced_accuracy_score(yv, pred))

    for k, (tr, va) in enumerate(cv.split(train, y, train["prompt_id"])):
        txt_tr, txt_va = train["text"].iloc[tr], train["text"].iloc[va]
        char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, lowercase=False,
                               sublinear_tf=True, max_features=300_000)
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=False, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=100_000)
        Xt_tr = sparse.hstack([char.fit_transform(txt_tr), word.fit_transform(txt_tr)]).tocsr()
        Xt_va = sparse.hstack([char.transform(txt_va), word.transform(txt_va)]).tocsr()
        sc = StandardScaler().fit(S[tr])
        Ss_tr, Ss_va = sc.transform(S[tr]), sc.transform(S[va])
        yt, yv = y[tr], y[va]

        # A) solo TF-IDF
        svc = LinearSVC(C=0.3, class_weight="balanced").fit(Xt_tr, yt)
        log("tfidf+LinearSVC", yv, svc.predict(Xt_va))

        # B) TF-IDF + rasgos de estilo escalados
        for w in (0.1, 0.3):
            Xc_tr = sparse.hstack([Xt_tr, sparse.csr_matrix(Ss_tr * w)]).tocsr()
            Xc_va = sparse.hstack([Xt_va, sparse.csr_matrix(Ss_va * w)]).tocsr()
            m = LinearSVC(C=0.3, class_weight="balanced").fit(Xc_tr, yt)
            log(f"tfidf+style(w={w})+LinearSVC", yv, m.predict(Xc_va))

        sgd = SGDClassifier(loss="modified_huber", alpha=2e-5, class_weight="balanced",
                            max_iter=60, random_state=0).fit(Xt_tr, yt)
        log("tfidf+SGD(modified_huber)", yv, sgd.predict(Xt_va))

        # C) solo estilo
        lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(Ss_tr, yt)
        log("style+LogReg", yv, lr.predict(Ss_va))
        hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_depth=4,
                                             random_state=0).fit(S[tr], yt)
        log("style+HistGB", yv, hgb.predict(S[va]))

        # D) mezcla: scores del SVC (softmax) + probabilidades de HistGB
        p_svc = softmax(svc.decision_function(Xt_va) * 3.0)
        p_hgb = hgb.predict_proba(S[va])
        for a in (0.3, 0.5):
            log(f"blend(svc,{1 - a:.1f}|histgb,{a:.1f})", yv, classes[(p_svc * (1 - a) + p_hgb * a).argmax(1)])

        print(f"fold {k} listo: " + ", ".join(f"{n}={v[-1]:.3f}" for n, v in scores.items()), flush=True)

    summary = {n: {"mean": round(float(np.mean(v)), 4), "folds": [round(x, 4) for x in v]}
               for n, v in scores.items()}
    print(json.dumps({n: s["mean"] for n, s in sorted(summary.items(), key=lambda t: -t[1]["mean"])}, indent=2))
    (ROOT / "reports" / "experiments_style.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
