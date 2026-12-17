"""Run from repository root: python -m scripts.partB_eta"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.artifacts import record as record_hash
from src.features import make_pipeline

SEED=42

def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(df):
    return df.to_markdown(index=False,floatfmt='.5f')

def main():
    train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv')
    y=train.delivery_time_min; yt=test.delivery_time_min
    a,b=train_test_split(train,test_size=.2,random_state=SEED)
    ya=a.delivery_time_min; yb=b.delivery_time_min
    freq=train.restaurant_id.value_counts().to_dict()
    cv=KFold(5,shuffle=True,random_state=SEED)
    version=sha('data/train.csv'); rows=[]; candidates=[]; sections=[]
    def record(name,pipe,mean,std,params):
        fitted=clone(pipe).fit(a,ya); val=rmse(yb,fitted.predict(b))
        rows.append(dict(run_id=f'R{len(rows)+1:03}',model=name,data_version=version,params_json=json.dumps(params),cv_rmse_mean=mean,cv_rmse_std=std,val_rmse=val,test_rmse=None,test_mae=None,test_r2=None,notes='5-fold training CV; fixed ETA validation split'))
        candidates.append((mean,pipe,rows[-1])); return fitted
    def single(name,model,linear=False):
        p=make_pipeline(model,freq,linear); scores=-cross_val_score(p,train,y,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
        return record(name,p,scores.mean(),scores.std(),{})
    def search(name,model,grid,linear=False,random=False):
        p=make_pipeline(model,freq,linear)
        cls=RandomizedSearchCV if random else GridSearchCV
        extra={'n_iter':20,'random_state':SEED} if random else {}
        s=cls(p,grid,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1,refit=False,**extra).fit(train,y)
        r=s.cv_results_; start=len(rows)
        for i,params in enumerate(r['params']):
            record(name,clone(p).set_params(**params),-r['mean_test_score'][i],r['std_test_score'][i],params)
        print(name, 'search complete', flush=True)
        sections.append('## '+name+' CV results\n'+table(pd.DataFrame(rows[start:])[['params_json','cv_rmse_mean','cv_rmse_std','val_rmse']]))
        return clone(p).set_params(**s.best_params_).fit(train,y)
    linear=single('LinearRegression',LinearRegression(),True)
    linear.fit(train,y)
    X=linear[:-1].transform(train); rank=np.linalg.matrix_rank(np.column_stack([np.ones(len(X)),X])); assert rank==X.shape[1]+1,(rank,X.shape)
    names=linear.named_steps['preprocess'].get_feature_names_out(); co=linear.named_steps['model'].coef_; idx=np.argsort(abs(co))[-3:][::-1]
    enc=linear.named_steps['preprocess'].named_transformers_['cat'].named_steps['encode']; sections.append('Omitted categorical baselines: '+', '.join(str(c[0]) for c in enc.categories_))
    sections.append(f'## Linear coefficients\nDesign rank: {rank}/{X.shape[1]+1}. Numeric coefficients are minutes per one training standard deviation; categorical coefficients are differences from the omitted category.\n'+table(pd.DataFrame({'feature':names[idx],'minutes':co[idx]})))
    print('Linear design rank:',rank,X.shape[1]+1,flush=True)
    search('KNN',KNeighborsRegressor(algorithm='brute'),{'model__n_neighbors':list(range(3,32,2))})
    grid={'model__alpha':np.logspace(-4,2,8).tolist()}
    search('Ridge',Ridge(),grid,True)
    lasso=search('Lasso',Lasso(max_iter=10000),grid,True)
    search('ElasticNet',ElasticNet(max_iter=10000,l1_ratio=.5),grid,True)
    zeros=lasso.named_steps['preprocess'].get_feature_names_out()[lasso.named_steps['model'].coef_==0]
    sections.append(f'## Regularisation interpretation\nLasso zero coefficients ({len(zeros)}): '+', '.join(zeros)+'. L1 has a corner at zero, permitting exact zeros; L2 smoothly shrinks coefficients. A zero dummy indicates no fitted difference from its baseline.')
    # Use enough bootstrap samples for every training row to get OOB predictions.
    rf=single('RandomForest',RandomForestRegressor(n_estimators=64,max_depth=7,min_samples_leaf=10,oob_score=True,random_state=SEED,n_jobs=1))
    rfmodel=rf.named_steps['model']; fn=rf.named_steps['preprocess'].get_feature_names_out(); bx=rf[:-1].transform(b)
    perm=permutation_importance(rfmodel,bx,yb,n_repeats=3,random_state=SEED,scoring='neg_root_mean_squared_error',n_jobs=1)
    imp=pd.DataFrame({'feature':fn,'impurity':rfmodel.feature_importances_,'permutation':perm.importances_mean})
    sections.append(f'## Forest diagnostics\nOOB R2: {rfmodel.oob_score_:.6f}; validation R2: {r2_score(yb,rf.predict(b)):.6f}.\n'+table(imp[['feature','impurity']].nlargest(5,'impurity'))+'\n\n'+table(imp[['feature','permutation']].nlargest(5,'permutation'))+'\nImpurity importance can favour many split opportunities; permutation measures validation performance loss and correlated features can share importance.')
    base=XGBRegressor(n_estimators=100,max_depth=3,learning_rate=.1,random_state=SEED,n_jobs=1,tree_method='hist')
    ep=make_pipeline(base,freq); ep[:-1].fit(a,ya); xa=ep[:-1].transform(a); xb=ep[:-1].transform(b)
    early=clone(base).set_params(n_estimators=100,early_stopping_rounds=10).fit(xa,ya,eval_set=[(xb,yb)],verbose=False)
    sections.append(f'## XGBoost early stopping\nBest iteration (zero-based): {early.best_iteration}. Early stopping used only on fixed validation split; CV estimators do not use it.')
    search('XGBoost',base,{'model__n_estimators':[15,25,35],'model__max_depth':[2,3,4],'model__learning_rate':[.03,.07,.12],'model__subsample':[.8,1.]},random=True)
    mean,pipe,chosen=min(candidates,key=lambda x:x[0]); final=clone(pipe).fit(train,y); pred=final.predict(test); baseline=rmse(yt,np.full(len(test),y.mean())); score=rmse(yt,pred); reduction=100*(1-score/baseline)
    rows.append(dict(chosen,run_id='FINAL',test_rmse=score,test_mae=mean_absolute_error(yt,pred),test_r2=r2_score(yt,pred),notes='Selected by minimum training CV RMSE; refitted on full train'))
    pd.DataFrame(rows).to_csv('experiments/experiment_log.csv',index=False)
    path=Path('models/eta_pipeline.joblib'); joblib.dump(final,path,compress=3); record_hash(path); assert path.stat().st_size<25_000_000; np.testing.assert_allclose(joblib.load(path).predict(test.head()),pred[:5])
    residual=yt.to_numpy()-pred; d=test.distance_km; bands=pd.cut(d,[-np.inf,3,7,np.inf],labels=['short','medium','long']).astype(object).fillna('distance missing')
    def segments(groups):
        return pd.DataFrame([{'segment':str(g),'n':int((groups==g).sum()),'RMSE':rmse(yt[groups==g],pred[groups==g]),'residual_std':float(np.std(residual[groups==g],ddof=1))} for g in sorted(groups.unique())])
    city=segments(test.city); distance=segments(bands); worst=distance.loc[distance.RMSE.idxmax(),'segment']; spread=distance.set_index('segment').residual_std
    report=f'''# ETA regression report\n\nTarget: delivery_time_min; supervised regression; RMSE in minutes. Baseline predicts training mean. Baseline test RMSE: {baseline:.6f}. Final model: {chosen['model']}; test RMSE: {score:.6f}; MAE: {mean_absolute_error(yt,pred):.6f}; R2: {r2_score(yt,pred):.6f}. Reduction: {reduction:.2f}%; 30% criterion {'met' if reduction>=30 else 'not met'}.\n\n## Leakage register\n| Excluded column | Reason |\n|---|---|\n| order_id | Identifier |\n| customer_id | Identifier, not used |\n| restaurant_id | Raw ID replaced by training frequency and restaurant attributes |\n| order_ts | Replaced by time features |\n| delivery_time_min | Target |\n| cancelled | Future outcome |\n| refund_issued | Future outcome |\n| is_value_outlier | Redundant derived flag |\n\nAssume prep_time_min is a kitchen estimate available at prediction time, and rider_load is a live dispatch snapshot; if unavailable in production these assumptions must be revisited. Training-only frequency counts use no target and are fixed across CV. Imputation, scaling and encoding fit inside each fold. Linear models drop first dummy. Selection uses minimum 5-fold training CV RMSE; fixed 80/20 ETA validation is diagnostic, test is reserved for final reporting.\n\n'''
    report+='\n\n'.join(sections)
    report+=f'\n\n## Final residual analysis\nMean: {residual.mean():.6f}; sample SD: {residual.std(ddof=1):.6f}.\n\n'+table(city)+'\n\nDistance bands: short <=3 km, medium >3 to 7 km, long >7 km.\n\n'+table(distance)+f'\n\nLong-distance residual spread ({spread["long"]:.2f}) is {"larger" if spread["long"]>spread["short"] else "not larger"} than short-distance spread ({spread["short"]:.2f}); communicate uncertainty accordingly. Typical absolute error is {mean_absolute_error(yt,pred):.2f} minutes. The least reliable distance segment is {worst}; synthetic data and assumed live features limit real-world generalisation.\n\n## Artifact\nSHA-256: `{sha(path)}`; bytes: {path.stat().st_size}. Reload prediction check passed. Never load untrusted joblib files.\n'
    Path('reports/partB_eta_model.md').write_text(report,encoding='utf-8')
    print(f'FINAL {chosen["model"]}: baseline RMSE={baseline:.6f}; test RMSE={score:.6f}; reduction={reduction:.2f}%; runs={len(rows)}; bytes={path.stat().st_size}',flush=True)

if __name__=='__main__': main()
