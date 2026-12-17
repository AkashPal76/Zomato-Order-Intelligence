"""Cancellation risk, using the fixed Part A split. Run from repository root."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.artifacts import record
from src.features import make_pipeline


def metrics(y,p,t=.5):
    z=p>=t
    tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
    pr=tp/max(1,tp+fp); re=tp/max(1,tp+fn); f=2*pr*re/max(1e-15,pr+re)
    assert np.allclose([pr,re,f],[precision_score(y,z,zero_division=0),recall_score(y,z,zero_division=0),f1_score(y,z,zero_division=0)])
    return dict(precision=pr,recall=re,F1=f,PR_AUC=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),TN=tn,FP=fp,FN=fn,TP=tp,cost=1000*(120*fn+15*fp)/len(y))


def main():
    train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv')
    y=train.cancelled.to_numpy(); yt=test.cancelled.to_numpy()
    freq=train.restaurant_id.value_counts().to_dict()
    def pipe(name, labels):
        if name=='Logistic': model=LogisticRegression()
        elif name=='Weighted logistic': model=LogisticRegression(class_weight='balanced')
        elif name=='SMOTE logistic': model=LogisticRegression()
        elif name=='Random forest': model=RandomForestClassifier(n_estimators=80,max_depth=8,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=2)
        else: model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,scale_pos_weight=(labels==0).sum()/(labels==1).sum(),random_state=42,n_jobs=2)
        p=make_pipeline(model,freq,linear='logistic' in name.lower())
        if name=='SMOTE logistic': p=ImbPipeline(p.steps[:-1]+[('smote',SMOTE(random_state=42)),p.steps[-1]])
        return p
    names=['Logistic','Weighted logistic','SMOTE logistic','Random forest','XGBoost']
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(train,y)); rows=[]; oofs={}
    for name in names:
        oof=np.zeros(len(y)); scores=[]
        for a,b in folds:
            p=pipe(name,y[a]); p.fit(train.iloc[a],y[a]); oof[b]=p.predict_proba(train.iloc[b])[:,1]; scores.append(metrics(y[b],oof[b]))
        s=pd.DataFrame(scores); row=s[['precision','recall','F1','PR_AUC','ROC_AUC']].mean().to_dict(); row.update(model=name,PR_std=s.PR_AUC.std(ddof=0)); rows.append(row); oofs[name]=oof
        print(name,row,flush=True)
    cv=pd.DataFrame(rows).set_index('model').sort_values('PR_AUC',ascending=False); best=cv.index[0]
    sweep=pd.DataFrame([dict(threshold=t,**metrics(y,oofs[best],t)) for t in np.arange(5,96)/100]); chosen=float(sweep.loc[sweep.cost.idxmin(),'threshold'])
    fitted={n:pipe(n,y).fit(train,y) for n in set([best,'Logistic','Weighted logistic','XGBoost'])}
    # Deliberately leaky diagnostic only; never used in selection.
    pre=fitted['Logistic'][:-1]; a=pre.transform(train); b=pre.transform(test)
    leak=LogisticRegression(max_iter=1000).fit(np.column_stack([a,train[['refund_issued','delivery_time_min']]]),y)
    leakauc=roc_auc_score(yt,leak.predict_proba(np.column_stack([b,test[['refund_issued','delivery_time_min']]]))[:,1])
    report=['# Cancellation risk — Stage 2',f'Positive class: cancelled=1. Train counts: {np.bincount(y).tolist()}; test counts: {np.bincount(yt).tolist()} (negative, positive). Dummy accuracy: {(yt==0).mean():.6f}; no-skill PR-AUC: {yt.mean():.6f}. PR-AUC is reported as average precision. Accuracy is dominated by negatives; ROC-AUC can obscure false positives in rare-event settings. PR-AUC focuses on positive retrieval and precision.',f'## Leakage audit\nDeliberately leaky logistic test ROC-AUC: {leakauc:.6f}. Refund and actual delivery time are post-order outcomes and excluded thereafter. Order ID and customer ID are identifiers; restaurant ID is replaced by frequency and metadata; order timestamp is replaced by time features; cancelled is target; is_value_outlier is redundant with value. Preparation time and rider load are assumed available estimates/snapshots at order time, as in ETA. Frequency counts use training inputs only, not labels.', '## Logistic diagnostics']
    for n in ['Logistic','Weighted logistic']:
        prob=fitted[n].predict_proba(test)[:,1]; report += [n,pd.DataFrame([metrics(yt,prob)]).to_markdown(index=False),pd.DataFrame({'order_id':test.order_id.head(),'probability':prob[:5],'prediction':(prob[:5]>=.5).astype(int)}).to_markdown(index=False)]
    report += ['Manual precision, recall and F1 assertions passed.', '## Stratified five-fold CV',cv.to_markdown(),f'Selected {best} by mean average precision. Near tie (gap below top fold SD): {cv.PR_AUC.iloc[0]-cv.PR_AUC.iloc[1]<cv.PR_std.iloc[0]}. SMOTE runs after preprocessing inside training folds only; interpolated dummy features are a limitation.']
    trees=[]
    for label,params in [('Unpruned',{}),('Pruned',{'max_depth':4,'min_samples_leaf':30})]:
        p=make_pipeline(DecisionTreeClassifier(random_state=42,criterion='gini',**params),freq).fit(train,y); m=p[-1]; g=1-sum((np.bincount(y)/len(y))**2); assert abs(g-m.tree_.impurity[0])<1e-9
        trees.append([label,average_precision_score(y,p.predict_proba(train)[:,1]),average_precision_score(yt,p.predict_proba(test)[:,1])])
    report += ['## Tree pruning',pd.DataFrame(trees,columns=['tree','train AP','test AP']).to_markdown(index=False),f'Root Gini {g:.9f}; assertion passed. Train-test gap changed from {trees[0][1]-trees[0][2]:.4f} to {trees[1][1]-trees[1][2]:.4f}.','```text\n'+export_text(m,feature_names=list(p[1].get_feature_names_out()),max_depth=4)+'\n```']
    final=fitted[best]; prob=final.predict_proba(test)[:,1]; results=pd.DataFrame([dict(threshold=t,**metrics(yt,prob,t)) for t in [chosen,.5]])
    report += [f'## Cost threshold\nOOF sweep 0.05–0.95; minimum cost threshold {chosen:.2f}; ties choose lowest threshold. Cost is INR per 1,000 orders.',results.to_markdown(index=False),sweep[['threshold','cost']].to_markdown(index=False)]
    x=fitted['XGBoost']; X=x[:-1].transform(test); model=x[-1]; expl=shap.TreeExplainer(model); sv=expl.shap_values(X); base=float(np.asarray(expl.expected_value).item()); margin=model.predict(X,output_margin=True); features=x[1].get_feature_names_out(); imp=np.abs(sv).mean(axis=0); risk=model.predict_proba(X)[:,1]; idx=[risk.argmax(),np.argsort(risk)[len(risk)//2],risk.argmin()]
    report += ['## XGBoost SHAP (raw log-odds)',pd.DataFrame({'feature':features,'mean_abs_SHAP':imp}).nlargest(5,'mean_abs_SHAP').to_markdown(index=False)]
    for label,i in zip(['Highest','Median','Lowest'],idx):
        assert abs(base+sv[i].sum()-margin[i])<1e-4
        top=np.argsort(abs(sv[i]))[-3:][::-1]; report += [f'{label}: order {test.order_id.iloc[i]}, probability {risk[i]:.6f}, base {base:.6f}, raw margin {margin[i]:.6f}, reconstructed {base+sv[i].sum():.6f}.',pd.DataFrame({'feature':features[top],'contribution':sv[i,top]}).to_markdown(index=False),f'Operations: {features[top[0]]} {"raises" if sv[i,top[0]]>0 else "lowers"} estimated cancellation risk most among the individual contributions; this is not causal evidence.']
    Path('models').mkdir(exist_ok=True); path=Path('models/cancel_pipeline.joblib'); joblib.dump(final,path,compress=3); record(path); assert path.stat().st_size<25_000_000; assert np.allclose(joblib.load(path).predict_proba(test.head()),final.predict_proba(test.head()))
    Path('models/cancel_threshold.json').write_text(json.dumps({'threshold':chosen,'model':best,'cost_fn':120,'cost_fp':15},indent=2)); sweep.to_csv('reports/cancel_cost_sweep.csv',index=False)
    report += [f'SHAP additivity passed for all three orders. Saved model: {path.stat().st_size} bytes; SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}. Reload prediction assertion passed. Never load untrusted joblib files.']
    Path('reports/partB_cancel_risk.md').write_text('\n\n'.join(report),encoding='utf-8'); print('Manual metrics, Gini, SHAP and reload assertions passed.'); print(results.to_string(index=False)); print('FINAL',best,chosen,path.stat().st_size)

if __name__=='__main__': main()
