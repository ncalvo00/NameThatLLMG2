"""Mezcla OOF: TF-IDF+estilo (LinearSVC) + embeddings de LLM (regresión logística).

Requiere data/train_embeddings.npz (salida del notebook 03). Mismos folds que experiments_style.py.
Uso: python src/blend_embeddings.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DATA_DIR, ROOT, load_train  # noqa: E402
from features import style_features  # noqa: E402


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


train = load_train()
y, groups = train["model"].to_numpy(), train["prompt_id"].to_numpy()
classes = np.array(sorted(set(y)))
emb = np.load(DATA_DIR / "train_embeddings.npz")
E = np.hstack([emb[k] for k in sorted(emb.files, key=lambda s: int(s[1:]))])
S = style_features(train["text"]).to_numpy(dtype=float)

P_svc, P_emb = np.zeros((len(y), len(classes))), np.zeros((len(y), len(classes)))
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(train, y, groups))
for k, (tr, va) in enumerate(folds):
    t_tr, t_va = train["text"].iloc[tr], train["text"].iloc[va]
    char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, lowercase=False,
                           sublinear_tf=True, max_features=300_000)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=False, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=100_000)
    sc = StandardScaler().fit(S[tr])
    X_tr = sparse.hstack([char.fit_transform(t_tr), word.fit_transform(t_tr), sparse.csr_matrix(sc.transform(S[tr]) * 0.1)]).tocsr()
    X_va = sparse.hstack([char.transform(t_va), word.transform(t_va), sparse.csr_matrix(sc.transform(S[va]) * 0.1)]).tocsr()
    svc = LinearSVC(C=0.3, class_weight="balanced").fit(X_tr, y[tr])
    P_svc[va] = softmax(svc.decision_function(X_va) * 3.0)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=2000, class_weight="balanced")).fit(E[tr], y[tr])
    P_emb[va] = lr.predict_proba(E[va])
    print(f"fold {k} ok", flush=True)


def score(P):
    return float(np.mean([balanced_accuracy_score(y[va], classes[P[va].argmax(1)]) for _, va in folds]))


res = {"tfidf_style_svc": score(P_svc), "embeddings_logreg": score(P_emb)}
for w in (0.3, 0.4, 0.5, 0.6, 0.7):
    res[f"blend_w_emb={w}"] = score(P_svc * (1 - w) + P_emb * w)
res = {k: round(v, 4) for k, v in res.items()}
print(json.dumps(res, indent=2))
(ROOT / "reports" / "blend_embeddings.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
