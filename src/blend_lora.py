"""Mezcla en el fold de validacion de Kaggle: probabilidades LoRA (val_probs.npy) + SVC TF-IDF+estilo.

Requiere data/val_probs.npy y data/val_idx.npy (salida del notebook 04 en modo val, descargados de Kaggle).
Los indices val_idx.npy son necesarios porque el reparto de StratifiedGroupKFold puede variar entre
versiones de scikit-learn (local vs Kaggle).
"""
import json
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.data import DATA_DIR, ROOT, load_train
from src.features import style_features


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    df = load_train()
    labels = sorted(df["model"].unique())
    y = df["model"].map({l: i for i, l in enumerate(labels)}).to_numpy()
    va = np.load(DATA_DIR / "val_idx.npy")
    P = np.load(DATA_DIR / "val_probs.npy")
    tr = np.setdiff1d(np.arange(len(df)), va)
    t = df["text"].to_numpy()

    char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, max_features=300_000, sublinear_tf=True)
    word = TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, token_pattern=r"(?u)\b\w+\b|[^\w\s]", sublinear_tf=True)
    S = style_features(t)
    sc = StandardScaler().fit(S.iloc[tr])

    def feats(idx, fit):
        a = char.fit_transform(t[idx]) if fit else char.transform(t[idx])
        b = word.fit_transform(t[idx]) if fit else word.transform(t[idx])
        return hstack([a, b, csr_matrix(sc.transform(S.iloc[idx]) * 0.1)]).tocsr()

    svc = LinearSVC(C=0.3, class_weight="balanced").fit(feats(tr, True), y[tr])
    Ps = softmax(3 * svc.decision_function(feats(va, False)))

    bal = lambda p: round(float(balanced_accuracy_score(y[va], p.argmax(1))), 4)
    out = {"lora": bal(P), "svc": bal(Ps), "blend": {str(w): bal(w * P + (1 - w) * Ps) for w in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)},
           "n_val": int(len(va)), "nota": "pesos elegidos sobre la misma validacion: estimacion optimista"}
    print(json.dumps(out, indent=2))
    (ROOT / "reports" / "blend_lora.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
