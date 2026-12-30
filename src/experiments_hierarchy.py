"""Clasificación jerárquica por familias de LLMs, CPU.

Desde la raíz: python src/experiments_hierarchy.py
"""
import argparse
import hashlib
import json
import time

import numpy as np
from scipy import sparse
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from data import ROOT, load_train
from features import style_features


def family(label):
    return label.split("-")[0]


def margins(model, x):
    m = model.decision_function(x)
    return np.column_stack([-m,m]) if m.ndim == 1 else m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--threads",type=int,default=2)
    args = parser.parse_args()
    start=time.perf_counter()
    df=load_train()
    text=df.text.astype(str).to_numpy()
    y=df.model.to_numpy()
    groups=df.prompt_id.to_numpy()
    classes=np.unique(y)
    yf=np.array([family(c) for c in y])
    fams=np.unique(yf)
    class_families=[family(c) for c in classes]
    lookup=np.array([list(fams).index(f) for f in class_families])
    S=style_features(text).to_numpy(dtype=np.float32)
    scores={}
    oof={}
    def log(name,va,p):
        pred=classes[p.argmax(axis=1)]
        score=balanced_accuracy_score(y[va],pred)
        scores.setdefault(name,[]).append(float(score))
        oof.setdefault(name,np.full(len(y),"",dtype=object))[va]=pred
        print(f"  {name}: {score:.4f}",flush=True)
    family_scores=[]
    def report():
        result={}
        for name,val in scores.items():
            present=oof[name]!=""
            result[name]={"mean":float(np.mean(val)),"folds":val,"oof_balanced_accuracy":float(balanced_accuracy_score(y[present],oof[name][present])),"n_oof":int(present.sum())}
        out={"seed":args.seed,"n_splits":5,"data_sha256":hashlib.sha256((ROOT/"data"/"train.csv").read_bytes()).hexdigest(),
             "sklearn_version":__import__("sklearn").__version__,"elapsed_seconds":round(time.perf_counter()-start,1),
             "family_balanced_accuracy_mean":float(np.mean(family_scores)),
             "note":"Exploratory: selecting a configuration on these folds may be optimistic.",
             "models":dict(sorted(result.items(),key=lambda i:-i[1]["mean"]))}
        p=ROOT/"reports"/f"experiments_hierarchy_seed{args.seed}{'_quick' if args.quick else ''}.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(out,indent=2),encoding="utf-8")
        return out
    def new():
        return LinearSVC(C=.3,class_weight="balanced",random_state=42)
    with threadpool_limits(limits=args.threads):
        for k,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=args.seed).split(text,y,groups),1):
            assert not set(groups[tr]) & set(groups[va])
            print(f"Fold {k}/5",flush=True)
            char=TfidfVectorizer(analyzer="char",ngram_range=(1,5),min_df=3,lowercase=False,sublinear_tf=True,max_features=300000,dtype=np.float32)
            word=TfidfVectorizer(ngram_range=(1,2),min_df=2,lowercase=False,sublinear_tf=True,max_features=100000,token_pattern=r"(?u)\b\w+\b|[^\w\s]",dtype=np.float32)
            sc=StandardScaler().fit(S[tr])
            a=sparse.hstack([char.fit_transform(text[tr]),word.fit_transform(text[tr]),sparse.csr_matrix(sc.transform(S[tr])*.1)],format="csr")
            b=sparse.hstack([char.transform(text[va]),word.transform(text[va]),sparse.csr_matrix(sc.transform(S[va])*.1)],format="csr")
            clf=new().fit(a,y[tr])
            base=margins(clf,b)
            log("referencia_tfidf_estilo_svc",va,base)
            # Dos niveles: familia, luego modelo dentro de la familia.
            fm=LinearSVC(C=.3,random_state=42).fit(a,yf[tr])
            fs=margins(fm,b)
            family_scores.append(float(balanced_accuracy_score(yf[va],fm.predict(b))))
            fp=log_softmax(fs*3,axis=1)
            cp=np.zeros_like(base)
            for f in fams:
                idx=np.where(np.array(class_families)==f)[0]
                if len(idx)>1:
                    mask=yf[tr]==f
                    m=new().fit(a[mask],y[tr][mask])
                    cp[:,idx]=log_softmax(margins(m,b)*3,axis=1)
            hierarchy=fp[:,lookup]+cp
            # Los scores softmax no son probabilidades calibradas.
            base_log=log_softmax(base*3,axis=1)
            log("jerarquico",va,hierarchy)
            for w in [.2,.4,.6]:
                log(f"blend_jerarquico_{w}",va,(1-w)*base_log+w*hierarchy)
                log(f"refuerzo_familia_{w}",va,base_log+w*fp[:,lookup])
            report()
            if args.quick: break
    out=report()
    print("\nResultados:",flush=True)
    for name,val in out["models"].items():
        print(f"{name:32} media={val['mean']:.4f} OOF={val['oof_balanced_accuracy']:.4f}")
    print(f"Tiempo total: {out['elapsed_seconds']:.1f} s")


if __name__=="__main__":
    main()
