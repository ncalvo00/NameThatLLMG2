"""V3: ensemble + agrupación temática inferida + penalización blanda de repeticiones.

Ejecutar desde raíz: python src/experiments_topic_assignment.py
Lee predictions_fold0_last.npz y los datos de entrenamiento.
La partición original procede del NPZ, no de recalcular GroupKFold.
No usa prompt_id ni etiquetas de validación para inferir grupos o asignar clases.
Los grupos reales se usan únicamente para verificar separación y medir agrupación.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, adjusted_rand_score
from data import ROOT, load_train

THRESHOLDS = [.88,.9,.91,.92,.93,.94,.95,.96,.97,.98]
WEIGHTS = [0.,.1,.2,.3,.4]
PENALTIES = [.5,1.,2.,4.]
# Seleccionada exploratoriamente usando fold 0: fijar antes de evaluar folds nuevos.
FIXED_WEIGHT = .3
FIXED_PENALTY = 2.
SEED = 42

def thematic_tree(texts):
    if len(texts) < 2:
        return None
    x = TfidfVectorizer(ngram_range=(1,2), min_df=1, sublinear_tf=True,
                        dtype=np.float32).fit_transform(texts)
    dist = np.maximum(1-(x@x.T).toarray(),0)
    dist = (dist+dist.T)*.5
    np.fill_diagonal(dist,0)
    return linkage(squareform(dist,checks=False),method="average")

def cluster(tree,threshold,n):
    if n < 2:
        return np.ones(n,dtype=int)
    return fcluster(tree,threshold,criterion="distance")

def pair_f1(labels,groups):
    a=labels[:,None]==labels[None,:]
    b=groups[:,None]==groups[None,:]
    np.fill_diagonal(a,False)
    np.fill_diagonal(b,False)
    return float(2*(a&b).sum()/max(a.sum()+b.sum(),1))

def train_threshold(texts,groups,train_indices):
    rng=np.random.default_rng(SEED)
    gs=np.unique(groups[train_indices])
    picked=rng.choice(gs,min(30,len(gs)),replace=False)
    subset=train_indices[np.isin(groups[train_indices],picked)]
    tree=thematic_tree([texts[i] for i in subset])
    fit={str(t):pair_f1(cluster(tree,t,len(subset)),groups[subset]) for t in THRESHOLDS}
    return max(THRESHOLDS,key=lambda t:fit[str(t)]),fit

def soft_assignment(scores, labels, penalty):
    """Permite repetir clases: el segundo uso añade penalty, el tercero 2*penalty, etc."""
    if penalty == 0:
        return scores.argmax(axis=1)
    pred=scores.argmax(axis=1).copy()
    n_classes=scores.shape[1]
    for c in np.unique(labels):
        idx=np.flatnonzero(labels==c)
        n=len(idx)
        if n<2:
            continue
        # N copias de cada clase: nunca se obliga a cubrir las 18 clases.
        base=-np.log(np.clip(scores[idx],1e-8,1))
        cost=np.tile(base,(1,n))+np.repeat(np.arange(n)*penalty,n_classes)
        rows,cols=linear_sum_assignment(cost)
        pred[idx[rows]]=cols%n_classes
    return pred

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--predictions",type=Path, help="Ruta a predictions_foldX_last.npz")
    args=parser.parse_args()
    start=time.perf_counter()
    if args.predictions is None:
        candidates=sorted((ROOT/"reports").rglob("predictions_fold0_last.npz"))
        if len(candidates)!=1:
            raise FileNotFoundError("Deja un solo predictions_fold0_last.npz en reports/ o usa --predictions RUTA")
        pred_path=candidates[0]
    else:
        pred_path=args.predictions
    with np.load(pred_path,allow_pickle=False) as data:
        va=data["val_idx"].copy()
        ids=data["ids"].astype(str)
        classes=data["classes"].astype(str)
        labels=data["labels"].astype(int)
        base=data["baseline"].astype(float)
        enc=data["encoder"].astype(float)
    df=load_train()
    texts=df["text"].astype(str).tolist()
    groups=df["prompt_id"].to_numpy()
    y=pd.Categorical(df["model"],categories=classes).codes
    if not (np.all((va>=0)&(va<len(df))) and len(np.unique(va))==len(va)):
        raise ValueError("Indices de validacion incorrectos")
    if not np.array_equal(df.iloc[va]["id"].astype(str).to_numpy(),ids):
        raise ValueError("IDs/orden de train.csv no coinciden con NPZ.")
    if not np.array_equal(y[va],labels):
        raise ValueError("Clases o etiquetas no coinciden.")
    if base.shape!=enc.shape or base.shape!=(len(va),len(classes)):
        raise ValueError("Probabilidades de forma inesperada")
    if not (np.isfinite(base).all() and np.isfinite(enc).all() and
            np.all(base>=0) and np.all(enc>=0) and
            np.allclose(base.sum(1),1,atol=1e-4) and np.allclose(enc.sum(1),1,atol=1e-4)):
        raise ValueError("Probabilidades invalidas")
    tr=np.setdiff1d(np.arange(len(df)),va)
    if set(groups[tr]) & set(groups[va]):
        raise ValueError("La particion NPZ contiene grupos compartidos.")
    threshold,fit=train_threshold(texts,groups,tr)
    print(f"Umbral tematico elegido SOLO en entrenamiento: {threshold:.2f}",flush=True)
    print(f"Validacion: {len(va)} textos; {len(classes)} clases",flush=True)
    scenarios=[]
    for scenario in range(5):
        rng=np.random.default_rng(scenario+920)
        if scenario==0:
            ix=np.arange(len(va))
            kind="fold_completo"
        else:
            # Prueba de estrés sintética: muestreo desigual por clase.
            # Las etiquetas solo sirven para construir el benchmark, no para predecir.
            rates=rng.uniform(.25,1.,len(classes))
            ix=np.flatnonzero(rng.random(len(va))<rates[labels])
            kind=f"desbalance_simulado_{scenario}"
        lab=cluster(thematic_tree([texts[va[i]] for i in ix]),threshold,len(ix))
        # Todo lo anterior a scoring usa exclusivamente textos y probabilidades.
        metric=lambda p:float(balanced_accuracy_score(labels[ix],p))
        result={"scenario":kind,"n":int(len(ix)),"n_clusters":int(len(np.unique(lab))),
                "clustering_pairwise_f1_diagnostic":pair_f1(lab,groups[va[ix]]),
                "clustering_ari_diagnostic":float(adjusted_rand_score(groups[va[ix]],lab)),
                "baseline":metric(base[ix].argmax(1)),
                "encoder":metric(enc[ix].argmax(1)),
                "variants":{}}
        for w in WEIGHTS:
            scores=(1-w)*base[ix]+w*enc[ix]
            result["variants"][f"w={w:g},penalty=0"]=metric(scores.argmax(1))
            for penalty in PENALTIES:
                result["variants"][f"w={w:g},penalty={penalty:g}"]=metric(soft_assignment(scores,lab,penalty))
        key=f"w={FIXED_WEIGHT:g},penalty={FIXED_PENALTY:g}"
        result["fixed_score"]=result["variants"][key]
        result["best_exploratory"]=max(result["variants"],key=result["variants"].get)
        scenarios.append(result)
        print(f"{kind:24} n={len(ix):3} SVC={result['baseline']:.4f} mezcla+asignacion={result['fixed_score']:.4f} F1_grupos={result['clustering_pairwise_f1_diagnostic']:.3f}",flush=True)
    out={"source_predictions":str(pred_path),"input_sha256":hashlib.sha256((ROOT/"data"/"train.csv").read_bytes()).hexdigest(),
         "prediction_sha256":hashlib.sha256(pred_path.read_bytes()).hexdigest(),
         "sklearn_version":__import__("sklearn").__version__,"n_val":len(va),
         "threshold":threshold,"threshold_fit_training":fit,
         "fixed_weight_encoder":FIXED_WEIGHT,"fixed_penalty":FIXED_PENALTY,
         "note":"Exploratory: fold 0 was used to select the fixed configuration. Other folds needed. Imbalanced scenarios are simulated; not official test scores. No exact group size or class quotas imposed.",
         "scenarios":scenarios,
         "mean_stress_baseline":float(np.mean([s["baseline"] for s in scenarios[1:]])),
         "mean_stress_fixed":float(np.mean([s["fixed_score"] for s in scenarios[1:]])),
         "elapsed_seconds":round(time.perf_counter()-start,1)}
    report=ROOT/"reports"/f"experiments_topic_assignment_{pred_path.stem}.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(f"Media escenarios desbalanceados: SVC={out['mean_stress_baseline']:.4f} V3={out['mean_stress_fixed']:.4f}")
    print("JSON:",report)

if __name__=="__main__":
    main()
