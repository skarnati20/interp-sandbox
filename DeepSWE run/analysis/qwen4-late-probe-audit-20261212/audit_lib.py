"""Independent, CPU-only refits for a frozen TRAIN comparison."""
from pathlib import Path
import json,warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.exceptions import ConvergenceWarning
ROOT=Path(__file__).resolve().parent

def load():
    with np.load(ROOT/'dataset.npz',allow_pickle=False) as f:x=f['X'].astype(np.float64);y=f['y'].copy();folds=f['folds'].copy()
    metadata=json.loads((ROOT/'metadata.json').read_text());return x.reshape(90,3,8,8192),y,folds,metadata

def scores(y,p,folds):
    failure=1-p; bad=y==0;good=y==1
    pair=float(np.mean((failure[bad,None]>failure[None,good])+0.5*(failure[bad,None]==failure[None,good])))
    auc=roc_auc_score(y,p);assert abs(auc-pair)<1e-12
    by_fold=[{'fold':int(k),'n':int(sum(folds==k)),'failures':int(sum((folds==k)&bad)),'auc':float(roc_auc_score(y[folds==k],p[folds==k])),'log_loss':float(log_loss(y[folds==k],p[folds==k],labels=[0,1]))} for k in sorted(set(folds))]
    return {'auc':float(auc),'mean_fold_auc':float(np.mean([q['auc'] for q in by_fold])),'log_loss':float(log_loss(y,p,labels=[0,1])),'failure_recall_at_half':float(np.mean(failure[bad]>=.5)),'false_failure_rate_at_half':float(np.mean(failure[good]>=.5)),'probability_sd':float(np.std(p)),'folds':by_fold}

def fit(x,y,train,evaluation,c):
    scaler=StandardScaler();a=scaler.fit_transform(x[train]);b=scaler.transform(x[evaluation]);model=LogisticRegression(C=float(c),max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning);model.fit(a,y[train])
    assert model.classes_.tolist()==[0,1]
    p=model.predict_proba(b)[:,list(model.classes_).index(1)];train_p=model.predict_proba(a)[:,1]
    return p,{'train_auc':float(roc_auc_score(y[train],train_p)),'train_accuracy':float(np.mean((train_p>=.5)==y[train])),'train_log_loss':float(log_loss(y[train],train_p,labels=[0,1])),'iterations':int(model.n_iter_[0])}

def nested(x,y,folds,spec,names):
    """Independently reproduce candidate/C selection with fresh fold-only scaling."""
    p=np.full(len(y),np.nan);chosen=[]
    for outer in sorted(set(folds)):
        train=np.flatnonzero(folds!=outer);evaluation=np.flatnonzero(folds==outer)
        inner=list(StratifiedKFold(3,shuffle=True,random_state=spec['inner_seed']+int(outer)).split(np.zeros(len(train)),y[train]));best=[]
        for j,name in enumerate(names):
            candidate=[]
            for c in spec['c_grid']:
                q=np.full(len(train),np.nan)
                for a,b in inner:q[b]=fit(x[:,j],y,train[a],train[b],c)[0]
                candidate.append((float(log_loss(y[train],q,labels=[0,1])),float(c)))
            loss,c=min(candidate,key=lambda z:z[0]);best.append((loss,c,j))
        loss,c,j=min(best,key=lambda z:z[0]);p[evaluation],info=fit(x[:,j],y,train,evaluation,c)
        chosen.append({'fold':int(outer),'candidate':names[j],'c':c,'inner_log_loss':loss,**info})
    assert np.isfinite(p).all();return p,{'scores':scores(y,p,folds),'choices':chosen}

def stratified(y,seed):
    f=np.full(len(y),-1,dtype=int)
    for k,(_,v) in enumerate(StratifiedKFold(4,shuffle=True,random_state=seed).split(np.zeros(len(y)),y)):f[v]=k
    return f
