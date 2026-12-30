"""NB-SVM: pond. supervisada de n-gramas, con validación agrupada por prompt.

Ejecutar desde raíz: python src/experiments_nbsvm.py
"""
import argparse
import hashlib
import json
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from data import ROOT, load_train
from features import style_features


def nb_svm(x, xv, st, sv, labels, classes, C=.3):
    binary = x.copy()
    binary.data[:] = 1
    total = np.asarray(binary.sum(axis=0)).ravel()
    output = np.empty((xv.shape[0], len(classes)))
    for j, cls in enumerate(classes):
        positive = labels == cls
        pos = np.asarray(binary[positive].sum(axis=0)).ravel()
        neg = total - pos
        # Probabilidades de presencia con suavizado beta-binomial.
        p = (pos + 1)/(positive.sum() + 2)
        q = (neg + 1)/((~positive).sum() + 2)
        ratio = np.log(p/q)
        # Evita amplificar n-gramas muy raros.
        weight = np.asarray(.25 + np.minimum(np.abs(ratio), 2.5)*np.sqrt(total/(total+15)), dtype=np.float32)
        a = sparse.hstack([x.multiply(weight),st],format="csr")
        b = sparse.hstack([xv.multiply(weight),sv],format="csr")
        m = LinearSVC(C=C,random_state=42).fit(a,positive)
        output[:,j] = m.decision_function(b)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--threads",type=int,default=2)
    args = parser.parse_args()
    start=time.perf_counter()
    df = load_train()
    text=df.text.astype(str).to_numpy()
    y=df.model.to_numpy()
    groups=df.prompt_id.to_numpy()
    classes=np.unique(y)
    S=style_features(text).to_numpy(dtype=np.float32)
    scores={}
    oof={}
    def log(name,va,p):
        pred=classes[p.argmax(axis=1)]
        score=balanced_accuracy_score(y[va],pred)
        scores.setdefault(name,[]).append(float(score))
        oof.setdefault(name,np.full(len(y),"",dtype=object))[va]=pred
        print(f"  {name}: {score:.4f}",flush=True)
    def report():
        result={}
        for name,val in scores.items():
            present=oof[name]!=""
            result[name]={"mean":float(np.mean(val)),"folds":val,"oof_balanced_accuracy":float(balanced_accuracy_score(y[present],oof[name][present])),"n_oof":int(present.sum())}
        out={"seed":args.seed,"n_splits":5,"data_sha256":hashlib.sha256((ROOT/"data"/"train.csv").read_bytes()).hexdigest(),
             "sklearn_version":__import__("sklearn").__version__,"elapsed_seconds":round(time.perf_counter()-start,1),
             "note":"Exploratory; model and blend comparisons on these same folds may be optimistic.",
             "models":dict(sorted(result.items(),key=lambda i:-i[1]["mean"]))}
        p=ROOT/"reports"/f"experiments_nbsvm_seed{args.seed}{'_quick' if args.quick else ''}.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(out,indent=2),encoding="utf-8")
        return out
    def standardize(p):
        return (p-p.mean(1,keepdims=True))/np.maximum(p.std(1,keepdims=True),1e-8)
    with threadpool_limits(limits=args.threads):
        for k,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=args.seed).split(text,y,groups),1):
            assert not set(groups[tr]) & set(groups[va])
            print(f"Fold {k}/5",flush=True)
            char=TfidfVectorizer(analyzer="char",ngram_range=(1,5),min_df=3,lowercase=False,sublinear_tf=True,max_features=300000,dtype=np.float32)
            word=TfidfVectorizer(ngram_range=(1,2),min_df=2,lowercase=False,sublinear_tf=True,max_features=100000,token_pattern=r"(?u)\b\w+\b|[^\w\s]",dtype=np.float32)
            a=sparse.hstack([char.fit_transform(text[tr]),word.fit_transform(text[tr])],format="csr")
            b=sparse.hstack([char.transform(text[va]),word.transform(text[va])],format="csr")
            sc=StandardScaler().fit(S[tr])
            st,sv=[sparse.csr_matrix(sc.transform(S[i])*.1) for i in [tr,va]]
            clf=LinearSVC(C=.3,class_weight="balanced",random_state=42).fit(sparse.hstack([a,st],format="csr"),y[tr])
            base=clf.decision_function(sparse.hstack([b,sv],format="csr"))
            log("referencia_tfidf_estilo_svc",va,base)
            for C in [.3,1.0]:
                nb=nb_svm(a,b,st,sv,y[tr],classes,C)
                log(f"nbsvm_C{C}",va,nb)
                log(f"blend_nbsvm_C{C}",va,.5*standardize(base)+.5*standardize(nb))
            report()
            if args.quick: break
    out=report()
    print("\nResultados:",flush=True)
    for name,val in out["models"].items():
        print(f"{name:32} media={val['mean']:.4f} OOF={val['oof_balanced_accuracy']:.4f}")
    print(f"Tiempo total: {out['elapsed_seconds']:.1f} s")


if __name__=="__main__":
    main()
