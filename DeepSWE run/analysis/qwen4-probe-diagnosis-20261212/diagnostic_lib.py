"""Small, reproducible TRAIN-only linear-probe experiments."""
from pathlib import Path
import json
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent

def load():
    with np.load(ROOT/'dataset.npz',allow_pickle=False) as f:
        data={k:f[k].copy() for k in f.files}
    return data,json.loads((ROOT/'metadata.json').read_text()),json.loads((ROOT/'experiment-spec.json').read_text())

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return {'failure_auc':float(roc_auc_score(1-y,1-p)),'log_loss':float(log_loss(y,p,labels=[0,1])),
            'accuracy':float(np.mean((p>=.5)==y)),
            'false_failure_rate':float(np.mean(p[y==1]<.5)),
            'failure_recall':float(np.mean(p[y==0]<.5)),
            'probability_sd':float(np.std(p))}

def transform(train,evaluation,recipe='standardized',dtype=np.float64):
    train=np.asarray(train,dtype=dtype);evaluation=np.asarray(evaluation,dtype=dtype)
    if recipe=='block_mean':
        train=train.reshape(len(train),4,2048).mean(axis=1)
        evaluation=evaluation.reshape(len(evaluation),4,2048).mean(axis=1)
    scaler=StandardScaler(with_std=recipe!='centered')
    train=scaler.fit_transform(train);evaluation=scaler.transform(evaluation)
    if recipe.startswith('pca'):
        components=int(recipe[3:])
        if np.all(train==0):
            return np.zeros((len(train),components)),np.zeros((len(evaluation),components))
        pca=PCA(n_components=components,svd_solver='full')
        train=pca.fit_transform(train);evaluation=pca.transform(evaluation)
    return train,evaluation

def representation(data,turn,recipe):
    x=data[f'X_{turn}'].astype(np.float64)
    if recipe.startswith('delta_'):
        return x-data['X_1'],recipe.removeprefix('delta_')
    return x,recipe

def fit(train,y,evaluation,c):
    model=LogisticRegression(C=float(c),max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(train,y)
    p=model.predict_proba(evaluation)[:,1]
    info={'train_accuracy':float(np.mean(model.predict(train)==y)),
          'train_log_loss':float(log_loss(y,model.predict_proba(train)[:,1],labels=[0,1])),
          'coefficient_norm':float(np.linalg.norm(model.coef_))}
    return p,info

def cv_grid(x,y,folds,grid,recipe='standardized',dtype=np.float64):
    predictions={c:np.full(len(y),np.nan) for c in grid}
    records={c:[] for c in grid}
    for fold in sorted(set(folds)):
        train=np.flatnonzero(folds!=fold);validation=np.flatnonzero(folds==fold)
        assert not set(train)&set(validation) and set(y[train])==set(y[validation])=={0,1}
        a,b=transform(x[train],x[validation],recipe,dtype)
        for c in grid:
            p,info=fit(a,y[train],b,c)
            predictions[c][validation]=p
            records[c].append({'fold':int(fold),**metrics(y[validation],p),**info})
    output=[]
    for c in grid:
        assert np.isfinite(predictions[c]).all()
        output.append({'c':float(c),'recipe':recipe,**metrics(y,predictions[c]),
                       'mean_fold_auc':float(np.mean([r['failure_auc'] for r in records[c]])),
                       'mean_train_accuracy':float(np.mean([r['train_accuracy'] for r in records[c]])),
                       'folds':records[c]})
    return output,predictions
