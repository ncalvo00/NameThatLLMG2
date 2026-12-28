"""V4: evaluación conjunta OOF de cinco folds sin reentrenar.
Ejecutar desde raíz: python src/experiments_cv_final.py
Requiere los NPZ de último epoch de V2 (fold 0) y V3 (folds 1–4),
train.csv y experiments_topic_assignment.py. No produce una métrica de Kaggle.
"""
import json
import time
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from experiments_topic_assignment import (
    ROOT, load_train, train_threshold, thematic_tree, cluster, soft_assignment,
)

WEIGHT = .3
TEMPERATURE_POWER = .5
PENALTY = 2.


def geometric_mix(base, encoder):
    p = np.exp(TEMPERATURE_POWER*((1-WEIGHT)*np.log(np.clip(base,1e-8,1))
                                    +WEIGHT*np.log(np.clip(encoder,1e-8,1))))
    return p/p.sum(axis=1,keepdims=True)


def scores(y, preds):
    return {k:float(balanced_accuracy_score(y,v)) for k,v in preds.items()}


def average(records):
    return {k:float(np.mean([r[k] for r in records])) for k in records[0]}


def main():
    start=time.perf_counter()
    df=load_train()
    texts=df.text.astype(str).tolist()
    prompts=df.prompt_id.to_numpy()
    classes=None
    y_all=np.full(len(df),-1,dtype=int)
    all_preds={}
    folds=[]
    for k in range(5):
        paths=sorted((ROOT/'reports').rglob(f'predictions_fold{k}_last.npz'))
        if len(paths)!=1:
            raise FileNotFoundError(f'Esperado un único NPZ de último epoch para fold {k} en reports/: {paths}')
        path=paths[0]
        with np.load(path,allow_pickle=False) as a:
            va=a['val_idx'].astype(int)
            ids=a['ids'].astype(str)
            labels=a['labels'].astype(int)
            cl=a['classes'].astype(str)
            b=a['baseline'].copy()
            e=a['encoder'].copy()
        if classes is None: classes=cl
        if not np.array_equal(classes,cl): raise ValueError('Orden de clases distinto entre folds')
        if len(np.unique(va))!=len(va) or np.any(va<0) or np.any(va>=len(df)) or np.any(y_all[va]!=-1):
            raise ValueError('Indices incorrectos o repetidos entre folds')
        if not np.array_equal(df.iloc[va].id.astype(str).to_numpy(),ids): raise ValueError('IDs no coinciden')
        if not np.array_equal(pd.Categorical(df.model,categories=classes).codes[va],labels): raise ValueError('Etiquetas no coinciden')
        for p in (b,e):
            if p.shape!=(len(va),len(classes)) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-4):
                raise ValueError('Probabilidades incorrectas')
        tr=np.setdiff1d(np.arange(len(df)),va)
        if set(prompts[tr]) & set(prompts[va]): raise ValueError('Prompts compartidos')
        threshold,_=train_threshold(texts,prompts,tr)
        results=[]
        for s in range(5):
            if s==0: ix=np.arange(len(va))
            else:
                rng=np.random.default_rng(s+920)
                rates=rng.uniform(.25,1.,len(classes))
                ix=np.flatnonzero(rng.random(len(va))<rates[labels])
            lab=cluster(thematic_tree([texts[va[i]] for i in ix]),threshold,len(ix))
            arithmetic=(1-WEIGHT)*b[ix]+WEIGHT*e[ix]
            geo=geometric_mix(b[ix],e[ix])
            pred={'baseline':b[ix].argmax(1),'encoder':e[ix].argmax(1),
                  'independent_blend':arithmetic.argmax(1),
                  'v3':soft_assignment(arithmetic,lab,PENALTY),
                  'v4':soft_assignment(geo,lab,PENALTY)}
            res=scores(labels[ix],pred)
            results.append({'scenario':s,'n':len(ix),'scores':res})
            if s==0:
                y_all[va]=labels
                for name,p in pred.items():
                    if name not in all_preds: all_preds[name]=np.full(len(df),-1,dtype=int)
                    all_preds[name][va]=p
        folds.append({'fold':k,'n':len(va),'threshold':threshold,'prediction_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                      'full':results[0]['scores'],'stress_mean':average([r['scores'] for r in results[1:]]),'scenarios':results})
        print(f"Fold {k} (n={len(va)}): SVC={res0(results,'baseline'):.4f} | V3={res0(results,'v3'):.4f} | V4={res0(results,'v4'):.4f}",flush=True)
    if np.any(y_all<0): raise ValueError('OOF incompleto')
    oof=scores(y_all,all_preds)
    out={'n_evaluated':len(df),'n_classes':len(classes),'full_oof':True,
         'input_sha256':hashlib.sha256((ROOT/'data'/'train.csv').read_bytes()).hexdigest(),
         'sklearn_version':__import__('sklearn').__version__,
         'configuration':{'weight_encoder':WEIGHT,'geometric_power':TEMPERATURE_POWER,'repeat_penalty':PENALTY},
         'notes':['V4 configuration selected exploratorily on fold 0, using mean of complete-fold score and mean simulated-imbalance score; folds 1–4 evaluated after pilot selection.',
                  'The overall OOF includes pilot fold 0; this is not a new untouched external test. V4 development follows inspection of V3 results.',
                  'Stress scenarios are synthetic and not official Kaggle metrics. No true validation prompt IDs or labels used to infer validation clusters or assign classes.'],
         'folds':folds,'oof':oof,'mean_folds':average([f['full'] for f in folds]),
         'mean_new_folds':average([f['full'] for f in folds[1:]]),
         'mean_stress':average([f['stress_mean'] for f in folds]),
         'mean_new_stress':average([f['stress_mean'] for f in folds[1:]]),
         'elapsed_seconds':round(time.perf_counter()-start,1)}
    p=ROOT/'reports'/'experiments_cv_final.json'
    p.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('OOF:',json.dumps(oof))
    print('Media folds 1–4:',out['mean_new_folds'])
    print('Media stress:',out['mean_stress'])
    print('JSON:',p)


def res0(results,name):
    return results[0]['scores'][name]


if __name__=='__main__': main()
