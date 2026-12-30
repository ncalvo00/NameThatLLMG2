"""V5: ensemble V4 + embeddings congelados, con los mismos cinco folds.
Uso desde raíz: python src/experiments_embeddings_v5.py --embeddings reports/transformer_v5/train_embeddings_v5.npz
No requiere GPU para evaluar embeddings ya extraídos.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

THRESHOLDS = [.88,.9,.91,.92,.93,.94,.95,.96,.97,.98]
SEED = 42
WEIGHTS = (.1,.2,.3,.4)

def thematic_tree(texts):
    if len(texts)<2: return None
    x=TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,dtype=np.float32).fit_transform(texts)
    dist=np.maximum(1-(x@x.T).toarray(),0)
    dist=(dist+dist.T)*.5
    np.fill_diagonal(dist,0)
    return linkage(squareform(dist,checks=False),method="average")

def cluster(tree,threshold,n):
    if n<2: return np.ones(n,dtype=int)
    return fcluster(tree,threshold,criterion="distance")

def pair_f1(labels,groups):
    a=labels[:,None]==labels[None,:]
    b=groups[:,None]==groups[None,:]
    np.fill_diagonal(a,False);np.fill_diagonal(b,False)
    return float(2*(a&b).sum()/max(a.sum()+b.sum(),1))

def train_threshold(texts,groups,tr):
    rng=np.random.default_rng(SEED)
    gs=np.unique(groups[tr])
    picked=rng.choice(gs,min(30,len(gs)),replace=False)
    subset=tr[np.isin(groups[tr],picked)]
    tree=thematic_tree([texts[i] for i in subset])
    return max(THRESHOLDS,key=lambda t:pair_f1(cluster(tree,t,len(subset)),groups[subset]))

def soft_assignment(scores, labels, penalty=2.):
    pred=scores.argmax(axis=1).copy()
    nc=scores.shape[1]
    for c in np.unique(labels):
        idx=np.flatnonzero(labels==c); n=len(idx)
        if n<2: continue
        base=-np.log(np.clip(scores[idx],1e-8,1))
        cost=np.tile(base,(1,n))+np.repeat(np.arange(n)*penalty,nc)
        rows,cols=linear_sum_assignment(cost)
        pred[idx[rows]]=cols%nc
    return pred

def logprob(x):
    return np.log(np.clip(x,1e-8,1))

def v4_v5_mix(b,e,extra=None,w=0.):
    z=.7*logprob(b)+.3*logprob(e)
    if extra is not None and w>0:
        z=(1-w)*z+w*logprob(extra)
    z=.5*z
    p=np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)

def centered(X,groups):
    # Quita la componente temática compartida, suavizando el efecto para grupos pequeños.
    out=X.copy()
    for g in np.unique(groups):
        idx=np.flatnonzero(groups==g)
        out[idx]-=X[idx].mean(axis=0)* (len(idx)/(len(idx)+2.))
    return out

def fit_lr(X,y):
    sc=StandardScaler().fit(X)
    clf=LogisticRegression(C=.02,max_iter=1500,class_weight="balanced",random_state=42)
    clf.fit(sc.transform(X),y)
    return sc,clf

def proba(model,X):
    sc,clf=model
    return clf.predict_proba(sc.transform(X))

def score(y,p):
    return float(balanced_accuracy_score(y,p))

def avg(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}

def run_v5(train_path,pred_dir,embedding_path,out_dir):
    start=time.perf_counter()
    train_path=Path(train_path);pred_dir=Path(pred_dir);out_dir=Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(train_path)
    train_hash=hashlib.sha256(train_path.read_bytes()).hexdigest()
    texts=df.text.astype(str).tolist(); groups=df.prompt_id.to_numpy()
    ids=df.id.astype(str).to_numpy()
    with np.load(embedding_path,allow_pickle=False) as a:
        if str(a["train_sha256"].item())!=train_hash or not np.array_equal(a["ids"].astype(str),ids):
            raise ValueError("Embeddings de un train.csv distinto o en otro orden.")
        keys=sorted([k for k in a.files if k.startswith("L") and k[1:].isdigit()],key=lambda k:int(k[1:]))
        if not keys: raise ValueError("No hay capas L<num> en el NPZ.")
        X=np.hstack([a[k].astype(np.float32) for k in keys])
        model_id=str(a["model_id"].item())
    if X.shape[0]!=len(df) or not np.isfinite(X).all(): raise ValueError("Embeddings no válidos.")
    n=len(df); y_all=np.full(n,-1,dtype=int)
    oof={k:np.full(n,-1,dtype=int) for k in ("baseline","encoder","embedding_raw","embedding_centered","v4","v5")}
    all_raw=None; all_center=None; all_mix=None
    classes=None; folds=[]; selected=None; pilot_grid=[]
    configs=[("v4",0.)]+[(name,w) for name in ("raw","centered","average") for w in WEIGHTS]
    with threadpool_limits(limits=4):
        for k in range(5):
            paths=sorted(pred_dir.rglob(f"predictions_fold{k}_last.npz"))
            if len(paths)!=1: raise FileNotFoundError(f"Se necesita exactamente 1 NPZ del fold {k}: {paths}")
            with np.load(paths[0],allow_pickle=False) as a:
                va=a["val_idx"].astype(int); y=a["labels"].astype(int); cls=a["classes"].astype(str)
                if classes is None:
                    classes=cls
                    all_raw=np.zeros((n,len(cls)),dtype=np.float32)
                    all_center=np.zeros_like(all_raw);all_mix=np.zeros_like(all_raw)
                if not np.array_equal(classes,cls): raise ValueError("Orden de clases distinto")
                if np.any(va<0) or np.any(va>=n) or len(np.unique(va))!=len(va) or np.any(y_all[va]>=0):
                    raise ValueError("Índices inválidos o duplicados")
                if not np.array_equal(a["ids"].astype(str),ids[va]): raise ValueError("IDs no coinciden")
                ye=pd.Categorical(df.model,categories=classes).codes
                if not np.array_equal(y,ye[va]): raise ValueError("Etiquetas no coinciden")
                b=a["baseline"].copy();e=a["encoder"].copy()
                for p in (b,e):
                    if p.shape!=(len(va),len(classes)) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-4):
                        raise ValueError("Probabilidades inválidas")
            tr=np.setdiff1d(np.arange(n),va)
            if set(groups[tr])&set(groups[va]): raise ValueError("Prompts compartidos")
            threshold=train_threshold(texts,groups,tr)
            print(f"Fold {k}: entrenando dos regresiones logísticas (CPU)...",flush=True)
            lr_raw=fit_lr(X[tr],ye[tr])
            lr_center=fit_lr(centered(X[tr],groups[tr]),ye[tr])
            if not np.array_equal(lr_raw[1].classes_,np.arange(len(classes))) or not np.array_equal(lr_center[1].classes_,np.arange(len(classes))):
                raise ValueError("Falta alguna clase en entrenamiento")
            raw=proba(lr_raw,X[va])
            scenarios=[]
            for s in range(5):
                if s==0: ix=np.arange(len(va))
                else:
                    rng=np.random.default_rng(s+920);rates=rng.uniform(.25,1.,len(classes))
                    ix=np.flatnonzero(rng.random(len(va))<rates[y])
                lab=cluster(thematic_tree([texts[va[i]] for i in ix]),threshold,len(ix))
                rel=proba(lr_center,centered(X[va[ix]],lab))
                extras={"raw":raw[ix],"centered":rel,"average":(raw[ix]+rel)*.5}
                p4=v4_v5_mix(b[ix],e[ix])
                pred={"baseline":b[ix].argmax(1),"encoder":e[ix].argmax(1),
                      "embedding_raw":raw[ix].argmax(1),"embedding_centered":rel.argmax(1),
                      "v4":soft_assignment(p4,lab)}
                scenarios.append(dict(s=s,ix=ix,lab=lab,extra=extras,pred=pred))
            def predict_config(config,scen):
                name,w=config;ix=scen["ix"]
                mix=v4_v5_mix(b[ix],e[ix],scen["extra"].get(name),w)
                return soft_assignment(mix,scen["lab"]),mix
            if k==0:
                for config in configs:
                    vals=[score(y[sc["ix"]],predict_config(config,sc)[0]) for sc in scenarios]
                    row={"mode":config[0],"weight":config[1],"full":vals[0],"stress":float(np.mean(vals[1:]))}
                    row["objective"]=(row["full"]+row["stress"])/2
                    pilot_grid.append(row)
                best=max(pilot_grid,key=lambda r:r["objective"])
                selected=(best["mode"],best["weight"])
                print("Configuración elegida SOLO en fold piloto 0:",selected,flush=True)
            res=[]
            for sc in scenarios:
                ix=sc["ix"]; p5,mix=predict_config(selected,sc)
                sc["pred"]["v5"]=p5
                values={name:score(y[ix],p) for name,p in sc["pred"].items()}
                res.append({"scenario":sc["s"],"n":len(ix),"scores":values})
                if sc["s"]==0:
                    y_all[va]=y
                    for name,p in sc["pred"].items(): oof[name][va]=p
                    all_raw[va]=raw; all_center[va]=sc["extra"]["centered"];all_mix[va]=mix
            f={"fold":k,"n":len(va),"threshold":threshold,"full":res[0]["scores"],
               "stress_mean":avg([r["scores"] for r in res[1:]]),"scenarios":res}
            folds.append(f)
            print(f"Fold {k}: Qwen={f['full']['embedding_raw']:.4f} | Qwen relativo={f['full']['embedding_centered']:.4f} | V4={f['full']['v4']:.4f} | V5={f['full']['v5']:.4f}",flush=True)
            print(f"  Stress V4={f['stress_mean']['v4']:.4f} | V5={f['stress_mean']['v5']:.4f}",flush=True)
    if np.any(y_all<0): raise ValueError("OOF incompleto")
    metrics={name:score(y_all,p) for name,p in oof.items()}
    report={"train_sha256":train_hash,"model_id":model_id,"layers":keys,"n":n,"n_classes":len(classes),
            "selected":{"mode":selected[0],"weight":selected[1]},"pilot_candidates":pilot_grid,
            "oof":metrics,"folds":folds,"mean_folds_1_4":avg([f["full"] for f in folds[1:]]),
            "mean_stress":avg([f["stress_mean"] for f in folds]),
            "mean_stress_1_4":avg([f["stress_mean"] for f in folds[1:]]),
            "elapsed_seconds":round(time.perf_counter()-start,1),
            "sklearn_version":__import__("sklearn").__version__,
            "notes":["V5 solo selecciona su peso y modo en fold 0, utilizando una media de puntuación completa y estrés.",
                     "Fold 0 está incluido en OOF; V5 se desarrolla después de conocer V4. No es evaluación externa ciega.",
                     "Las etiquetas de validación solo se usan para evaluar y construir escenarios sintéticos; prompt_id no interviene en la inferencia de grupos de validación.",
                     "No se fuerzan tamaños de grupo ni cuotas por clase; las repeticiones están permitidas.",
                     "Si V4 gana el piloto, V5 conserva V4. No se garantiza mejora. No son resultados oficiales de Kaggle."]}
    (out_dir/"experiments_embeddings_v5.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    np.savez_compressed(out_dir/"v5_oof_predictions.npz",ids=ids,classes=classes,labels=y_all,
                         prob_embedding_raw=all_raw,prob_embedding_centered=all_center,prob_v5=all_mix,
                         **{f"pred_{k}":p for k,p in oof.items()})
    print("RESULTADOS FINALES",flush=True)
    print("OOF:",json.dumps(metrics,indent=2),flush=True)
    print("Media folds 1–4:",report["mean_folds_1_4"],flush=True)
    print("Media estrés:",report["mean_stress"],flush=True)
    return report

def cli():
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=Path,default=Path("data/train.csv"))
    p.add_argument("--pred-dir",type=Path,default=Path("reports"))
    p.add_argument("--embeddings",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("reports/transformer_v5"))
    a=p.parse_args()
    run_v5(a.train,a.pred_dir,a.embeddings,a.output)

if __name__=="__main__":
    cli()
