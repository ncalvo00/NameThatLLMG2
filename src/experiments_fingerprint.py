"""Experimentos de atribución mediante huellas estilísticas, CPU.

Desde la raíz: python src/experiments_fingerprint.py
No modifica los scripts ni los informes anteriores.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics.pairwise import rbf_kernel
from threadpoolctl import threadpool_limits

from data import ROOT, load_train
from features import style_features

TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+|[^\w\s]|\n")
FUNCTIONS = set(ENGLISH_STOP_WORDS) | set("although though because while whereas yet still rather instead even much many few might must shall would could should may cannot don't doesn't isn't aren't didn't wasn't weren't it's that's there's they're we're you've i've".split())
PUNCT = "—–-:;,.!?()[]“”‘’'\"…"

def masked_text(text):
    """Conserva palabras funcionales, puntuación, mayúsculas y forma de palabras."""
    out = []
    for tok in TOKEN.findall(text):
        lo = tok.lower()
        if lo in FUNCTIONS:
            out.append(tok)
        elif tok[0].isalpha():
            prefix = "A" if tok[0].isupper() else "a"
            out.append(prefix + str(min(len(tok), 10)))
        elif tok.isdigit():
            out.append("DIG" + str(min(len(tok), 5)))
        elif tok == "\n":
            out.append("NEWLINE")
        else:
            out.append(tok)
    return " ".join(out)

def suffix_text(text):
    out = []
    for tok in TOKEN.findall(text):
        lo = tok.lower()
        if lo in FUNCTIONS:
            out.append(lo)
        elif tok[0].isalpha():
            out.append("_" + lo[-3:] if len(lo) > 3 else "_")
        elif tok.isdigit():
            out.append("DIG")
        elif tok == "\n":
            out.append("NEWLINE")
        else:
            out.append(tok)
    return " ".join(out)

def enhanced_features(texts):
    rows = []
    for s in texts:
        words = re.findall(r"\b\w+(?:['’]\w+)?\b", s)
        low = [w.lower() for w in words]
        n = max(1, len(words))
        sentences = [x for x in re.split(r"(?<=[.!?])\s+", s) if x.strip()]
        lens = np.array([len(re.findall(r"\b\w+\b", x)) for x in sentences] or [0])
        count = Counter(low)
        f = [np.log1p(len(s)), np.log1p(n), np.log1p(len(sentences)),
             np.median(lens), np.percentile(lens, 25), np.percentile(lens, 75),
             lens[0], lens[-1], lens.std(), len(set(low))/n,
             sum(v == 1 for v in count.values())/n,
             sum(v == 2 for v in count.values())/n,
             s.count("\n"), s.count("\n\n"), s.count("  "),
             sum(len(w)<=3 for w in words)/n,
             sum(len(w)>=12 for w in words)/n]
        f += [sum(len(w)==i for w in words)/n for i in range(1,16)]
        f += [count.get(w,0)/n for w in sorted(FUNCTIONS)]
        for p in PUNCT:
            f.extend([100*s.count(p)/n, float(p in s), float(p in s[:100]), float(p in s[-100:]),
                      100*s.count(" "+p)/n, 100*s.count(p+" ")/n])
        f += [float(s.endswith(p)) for p in PUNCT]
        rows.append(f)
    return np.asarray(rows, dtype=np.float32)

def tfidf_pair(texts, tr, va, **kw):
    v = TfidfVectorizer(dtype=np.float32, sublinear_tf=True, lowercase=False, **kw)
    x = v.fit_transform([texts[i] for i in tr])
    z = v.transform([texts[i] for i in va])
    return x, z

def join(parts, weights):
    return tuple(sparse.hstack([p[j]*w for p,w in zip(parts,weights)], format="csr") for j in (0,1))

def kernel_pair(pair):
    x,z = pair
    return (x @ x.T).toarray(), (z @ x.T).toarray()

def mix_kernels(parts, weights):
    return tuple(sum(w*p[j] for w,p in zip(weights,parts)) for j in (0,1))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Solo primer fold: prueba de funcionamiento")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    start = time.perf_counter()
    df = load_train()
    texts = df["text"].astype(str).tolist()
    y = df["model"].to_numpy()
    groups = df["prompt_id"].to_numpy()
    old = style_features(texts).to_numpy(dtype=np.float32)
    extra = enhanced_features(texts)
    masks = [masked_text(t) for t in texts]
    ends = [suffix_text(t) for t in texts]
    bounds = [t[:100]+" ENDING "+t[-120:] for t in texts]
    cv = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    scores, preds = {}, {}
    tested = []
    def log(name, va, pred):
        score = balanced_accuracy_score(y[va], pred)
        scores.setdefault(name, []).append(float(score))
        preds.setdefault(name, np.full(len(y), "", dtype=object))[va] = pred
        print(f"  {name}: {score:.4f}", flush=True)

    def report():
        summary = {}
        for name, vals in scores.items():
            present = preds[name] != ""
            summary[name] = {"mean": float(np.mean(vals)), "folds": vals,
                             "oof_balanced_accuracy": float(balanced_accuracy_score(y[present], preds[name][present])),
                             "n_oof": int(present.sum())}
        out = {"seed": args.seed, "n_splits": args.folds, "folds_completed": len(tested),
               "data_sha256": hashlib.sha256((ROOT/"data"/"train.csv").read_bytes()).hexdigest(),
               "sklearn_version": __import__("sklearn").__version__,
               "elapsed_seconds": round(time.perf_counter()-start,1),
               "note": "Comparación exploratoria; elegir el mejor usando estos mismos folds puede resultar optimista.",
               "models": dict(sorted(summary.items(), key=lambda item:-item[1]["mean"]))}
        suffix = "_quick" if args.quick else ""
        path = ROOT/"reports"/f"experiments_fingerprint_seed{args.seed}{suffix}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    with threadpool_limits(limits=args.threads):
        for k,(tr,va) in enumerate(cv.split(texts,y,groups), 1):
            if set(groups[tr]) & set(groups[va]):
                raise RuntimeError("Prompts compartidos entre train y validación")
            print(f"Fold {k}/{args.folds} ({len(tr)} train, {len(va)} val)", flush=True)
            char = tfidf_pair(texts,tr,va,analyzer="char",ngram_range=(1,5),min_df=3,max_features=300000)
            word = tfidf_pair(texts,tr,va,ngram_range=(1,2),min_df=2,max_features=100000,
                              token_pattern=r"(?u)\b\w+\b|[^\w\s]")
            sc = StandardScaler().fit(old[tr])
            oldpair = tuple(sparse.csr_matrix(sc.transform(old[i])) for i in (tr,va))
            base = join([char,word,oldpair],[1,1,.1])
            clf = LinearSVC(C=.3,class_weight="balanced",random_state=42).fit(base[0],y[tr])
            log("referencia_tfidf_estilo_svc",va,clf.predict(base[1]))
            del base
            mask = tfidf_pair(masks,tr,va,tokenizer=str.split,token_pattern=None,ngram_range=(1,5),min_df=3,max_features=65000)
            suffix = tfidf_pair(ends,tr,va,tokenizer=str.split,token_pattern=None,ngram_range=(1,3),min_df=3,max_features=65000)
            bound = tfidf_pair(bounds,tr,va,analyzer="char",ngram_range=(2,5),min_df=3,max_features=50000)
            sx = StandardScaler().fit(extra[tr])
            dense = tuple(np.clip(sx.transform(extra[i]),-5,5) for i in (tr,va))
            styl = tuple(sparse.csr_matrix(a/np.sqrt(a.shape[1])) for a in dense)
            enhanced = join([char,word,mask,suffix,bound,oldpair,styl],[.8,.7,1,.7,.5,.08,1.5])
            for C in (.3,1.0):
                clf = LinearSVC(C=C,class_weight="balanced",random_state=42).fit(enhanced[0],y[tr])
                log(f"huella_lineal_C{C}",va,clf.predict(enhanced[1]))
            del enhanced
            # Kernel aditivo: los bloques estilísticos y léxicos tienen pesos propios.
            kc,kw,km,ks,kb = [kernel_pair(p) for p in (char,word,mask,suffix,bound)]
            kd = (rbf_kernel(dense[0],gamma=1/dense[0].shape[1]),
                  rbf_kernel(dense[1],dense[0],gamma=1/dense[0].shape[1]))
            ko = (rbf_kernel(oldpair[0],gamma=1/oldpair[0].shape[1]),
                  rbf_kernel(oldpair[1],oldpair[0],gamma=1/oldpair[0].shape[1]))
            for variant,weights in [("mixto",[.22,.13,.19,.12,.08,.16,.10]),("estilo",[.10,.05,.22,.11,.08,.28,.16])]:
                ka,kv = mix_kernels([kc,kw,km,ks,kb,kd,ko],weights)
                for C in (3,15):
                    clf = SVC(kernel="precomputed",C=C,class_weight="balanced",decision_function_shape="ovr").fit(ka,y[tr])
                    log(f"kernel_{variant}_C{C}",va,clf.predict(kv))
                del ka,kv
            tested.append(k)
            report()
            if args.quick:
                break
    out = report()
    print("\nResultados:", flush=True)
    for name,v in out["models"].items():
        print(f"{name:32} media={v['mean']:.4f} OOF={v['oof_balanced_accuracy']:.4f}")
    print(f"Tiempo total: {out['elapsed_seconds']:.1f} s")

if __name__ == "__main__":
    main()
