"""CPU neural challenger; run from repository root."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.artifacts import load_pipeline, record
from src.features import make_pipeline


class CancelMLP(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n,64), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Linear(64,32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32,1))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                nn.init.zeros_(layer.bias)
    def forward(self, x):
        return self.net(x).squeeze(-1)

def dense(pre, df):
    x = pre.transform(df)
    return torch.tensor(x.toarray() if hasattr(x,'toarray') else np.asarray(x), dtype=torch.float32)

def logits(model, x):
    model.eval()
    with torch.no_grad():
        return model(x)

def xgboost_reference(train, test):
    """Stage 2 XGBoost configuration: OOF cost threshold, then a full refit."""
    y=train.cancelled.to_numpy()
    def build(labels):
        return make_pipeline(XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,scale_pos_weight=(labels==0).sum()/(labels==1).sum(),random_state=42,n_jobs=2),None)
    oof=np.zeros(len(y))
    for i,j in StratifiedKFold(5,shuffle=True,random_state=42).split(train,y):
        oof[j]=build(y[i]).fit(train.iloc[i],y[i]).predict_proba(train.iloc[j])[:,1]
    grid=np.arange(5,96)/100
    costs=[metrics(y,oof,t)['cost_INR_per_1000'] for t in grid]
    threshold=float(grid[int(np.argmin(costs))])
    return threshold,build(y).fit(train,y).predict_proba(test)[:,1]

def metrics(y, p, t):
    pred = p >= t
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=t, PR_AUC=average_precision_score(y,p), recall=recall_score(y,pred,zero_division=0), precision=precision_score(y,pred,zero_division=0), cost_INR_per_1000=1000*(120*fn+15*fp)/len(y), FP=fp,FN=fn)

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv')
    tree=load_pipeline('models/cancel_pipeline.joblib')
    rule=json.loads(Path('models/cancel_threshold.json').read_text())
    a,b=train_test_split(train,test_size=.2,stratify=train.cancelled,random_state=42)
    # The brief requires the same fitted Stage 2 preprocessing (no refit).
    pre=tree[:-1]
    x,v=dense(pre,a),dense(pre,b)
    y=torch.tensor(a.cancelled.to_numpy(),dtype=torch.float32)
    vy=b.cancelled.to_numpy()
    n=x.shape[1]; model=CancelMLP(n)
    formula=(n*64+64)+(64*32+32)+(32+1)+2*64+2*32
    actual=sum(p.numel() for p in model.parameters()); assert formula==actual
    print('Parameter counts:',formula,actual,flush=True)
    weight=float((y==0).sum()/(y==1).sum())
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2)
    loader=DataLoader(TensorDataset(x,y),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(42))
    best=-1.; stale=0; history=[]
    for epoch in range(1,61):
        model.train(); total=0.; lr=opt.param_groups[0]['lr']
        for xb,yb in loader:
            opt.zero_grad()
            out=model(xb)
            loss=loss_fn(out,yb)
            loss.backward()
            opt.step()
            total+=loss.item()*len(xb)
        p=torch.sigmoid(logits(model,v)).numpy(); ap=average_precision_score(vy,p)
        sched.step(ap)
        history.append(dict(epoch=epoch,loss=total/len(y),val_PR_AUC=ap,lr=lr,next_lr=opt.param_groups[0]['lr']))
        if ap>best:
            best=ap; best_epoch=epoch; state=copy.deepcopy(model.state_dict()); stale=0
        else: stale+=1
        if stale>=8: break
    model.load_state_dict(state); before=logits(model,v)
    path=Path('models/cancel_mlp.pt'); torch.save(model.state_dict(),path); record(path)
    fresh=CancelMLP(n); fresh.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    delta=(before-logits(fresh,v)).abs().max().item(); assert delta<=1e-6
    assert path.stat().st_size<25_000_000
    vp=torch.sigmoid(before).numpy()
    sweep=pd.DataFrame([metrics(vy,vp,t) for t in np.arange(5,96)/100]); threshold=float(sweep.loc[sweep.cost_INR_per_1000.idxmin(),'threshold'])
    # All choices fixed before test predictions.
    yp=test.cancelled.to_numpy(); npred=torch.sigmoid(logits(fresh,dense(pre,test))).numpy(); tp=tree.predict_proba(test)[:,1]
    xgb_threshold,xp=xgboost_reference(train,test)
    table=pd.DataFrame([dict(model=rule['model'],**metrics(yp,tp,rule['threshold'])),dict(model='MLP',**metrics(yp,npred,threshold))])
    reference=pd.DataFrame([dict(model='XGBoost (Stage 2 runner-up)',**metrics(yp,xp,xgb_threshold))])
    t,m=table.iloc[0],table.iloc[1]
    winner='MLP' if m.cost_INR_per_1000<t.cost_INR_per_1000 else rule['model']
    explained=('Its coefficients are directly interpretable' if 'ogistic' in rule['model'] else 'The tree has existing SHAP explanations')+', whereas the MLP lacks equivalent explanations.'
    recommendation=f'Prefer {winner} under the specified operating-cost objective. The MLP test average precision is {m.PR_AUC:.4f} versus {t.PR_AUC:.4f} for {rule["model"]}; costs are INR {m.cost_INR_per_1000:.2f} and {t.cost_INR_per_1000:.2f} per 1,000 orders respectively. {explained} A neural release would require explainability and prospective validation before replacing the existing service. This is a retrospective recommendation, not test-driven threshold tuning.'
    report=f'''# Part B Stage 3 — Neural challenger

Same Part A split and the fitted Stage 2 preprocessing of the selected {rule['model']} pipeline (no refit), converted to dense arrays. Preprocessing was fitted on all Stage 2 training rows, including this stage's validation rows; no test rows were used. This is the assignment's required reuse, but validation is not fully independent of preprocessing. Weighted logits are not calibrated probabilities.

Input width {n}; Linear 64, BatchNorm, ReLU, Linear 32, BatchNorm, ReLU, Linear 1. He initialization for all linear layers. Formula: ({n} × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1) + 2 × 64 + 2 × 32 = {formula}; PyTorch count {actual}; assertion passed.

Training rows {len(a)}, validation rows {len(b)}, test rows {len(test)}. Positive weight {weight:.6f}; Adam, batch 256, seed 42. ReduceLROnPlateau patience 2, factor 0.5; early stopping patience 8, cap 60. Best epoch {best_epoch}, stopped at {epoch} ({'early stopping' if stale>=8 else 'epoch cap'}). Best validation average precision {best:.6f}.

## Epoch history

{pd.DataFrame(history).to_markdown(index=False,floatfmt='.8f')}

## Checkpoint

Reload max absolute logit difference {delta:.9g}; assertion passed. Size {path.stat().st_size} bytes. Only load trusted weights.

## Threshold and test comparison

MLP threshold {threshold:.2f} chosen on validation predictions using 0.05–0.95 grid, minimum 120 FN + 15 FP, lowest threshold on ties. Stage 2 threshold {rule['threshold']} retained from OOF selection. PR-AUC is average precision. Test used only for final reporting.

{table.to_markdown(index=False,floatfmt='.6f')}

For reference against the tree model, the Stage 2 XGBoost configuration (the cross-validation runner-up) with its own out-of-fold cost threshold {xgb_threshold:.2f}, chosen on the same five folds and the same grid before test predictions:

{reference.to_markdown(index=False,floatfmt='.6f')}

## Recommendation

{recommendation}
'''
    Path('reports/partB_neural_challenger.md').write_text(report,encoding='utf-8')
    Path('models/cancel_mlp_threshold.json').write_text(json.dumps(dict(threshold=threshold,input_features=n),indent=2))
    print(f'Best epoch {best_epoch}; stopped {epoch}; reload delta {delta}; bytes {path.stat().st_size}')
    print(table.to_string(index=False)); print('Recommendation:',winner)

if __name__=='__main__': main()
