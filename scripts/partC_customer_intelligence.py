"""Reproduce Part C from the repository root; no changes to Part A/B data."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
COLS = ['monthly_orders','avg_order_value_inr','promo_share','late_night_share']

def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt='.6f')

def fit_cf(ratings):
    matrix = ratings.pivot(index='user_id',columns='restaurant_id',values='rating')
    means = matrix.mean(axis=1)
    centered = matrix.sub(means,axis=0).fillna(0)
    sim = pd.DataFrame(cosine_similarity(centered.T),index=matrix.columns,columns=matrix.columns)
    return matrix, means, centered, sim, ratings.rating.mean()

def predict(fit,u,i):
    matrix,means,centered,sim,global_mean = fit
    if u not in means: return float(global_mean)
    if i not in sim: return float(means[u])
    neighbors = [(float(sim.at[i,j]),j) for j in matrix.loc[u].dropna().index if j != i and sim.at[i,j]>0]
    neighbors.sort(key=lambda p:(-p[0],p[1]))
    neighbors=neighbors[:10]
    if not neighbors: return float(means[u])
    return float(means[u]+sum(s*centered.at[u,j] for s,j in neighbors)/sum(abs(s) for s,j in neighbors))

def main():
    customers=pd.read_csv('data/customers.csv')
    x=StandardScaler().fit_transform(customers[COLS]); d=cdist(x,x)
    models={}; ks=[]
    for k in range(2,8):
        m=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(x); models[k]=m
        same=m.labels_[:,None]==m.labels_[None,:]
        ks.append({'K':k,'WCSS':m.inertia_,'Dunn':d[~same].min()/d[same].max()})
    k=3; m=models[k]; assert max(ks,key=lambda r:r['Dunn'])['K']==k
    profiles=[]
    for j in range(k):
        group=customers.loc[m.labels_==j,COLS]; avg=group.mean()
        if j==np.argmax(m.cluster_centers_[:,1]): name,action='Premium late-night','Offer late-night premium restaurant bundles'
        elif j==np.argmax(m.cluster_centers_[:,0]): name,action='Frequent promo users','Offer targeted loyalty coupons'
        else: name,action='Occasional budget users','Offer low-minimum basket reactivation deals'
        profiles.append({'Cluster':j,'Name':name,'Size':len(group),**avg.to_dict(),'Action':action})
    assert sum(p['Size'] for p in profiles)==len(customers)
    pca=PCA().fit(x); ratios=pca.explained_variance_ratio_; assert abs(ratios.sum()-1)<1e-6
    n95=int(np.searchsorted(np.cumsum(ratios),.95)+1)
    coords=pca.transform(m.cluster_centers_)[:,:2]
    train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv'); orders=pd.concat([train,test],ignore_index=True)
    assert orders.order_id.is_unique
    features=['items','order_value_inr','distance_km','prep_time_min','rider_load']; a=orders[features].fillna(orders[features].median()); assert not a.isna().any().any()
    v=a.order_value_inr; q1,q3=v.quantile([.25,.75]); iqr=q3-q1
    flags={'Z-score':abs((v-v.mean())/v.std(ddof=0))>3,'IQR':(v<q1-1.5*iqr)|(v>q3+1.5*iqr)}
    iso={c:IsolationForest(contamination=c,random_state=SEED).fit_predict(a)==-1 for c in [.005,.01,.02]}
    flags['Isolation Forest']=iso[.01]
    truth=set(pd.read_csv('data/anomaly_truth.csv').order_id); y=orders.order_id.isin(truth).to_numpy(); assert y.sum()>0
    def score(name,flag):
        flag=np.asarray(flag); tp=int((flag&y).sum()); count=int(flag.sum()); p=tp/count if count else 0; r=tp/y.sum(); f=2*p*r/(p+r) if p+r else 0
        return {'Method':name,'Flagged':count,'TP':tp,'Precision':p,'Recall':r,'F1':f}
    scores=[score(n,f) for n,f in flags.items()]; sensitivity=[score(str(c),f) for c,f in iso.items()]
    ratings=pd.read_csv('data/interactions.csv'); assert not ratings.duplicated(['user_id','restaurant_id']).any()
    sparsity=1-len(ratings)/(ratings.user_id.nunique()*ratings.restaurant_id.nunique())
    tr,te=train_test_split(ratings,test_size=.2,random_state=SEED); fit=fit_cf(tr)
    preds=[predict(fit,u,i) for u,i in zip(te.user_id,te.restaurant_id)]
    base=mean_squared_error(te.rating,np.full(len(te),fit[-1]))**.5; rmse=mean_squared_error(te.rating,preds)**.5
    assert rmse<base and .85<=rmse<=1.05
    full=fit_cf(ratings); rec=[]
    for u in [1,2,3]:
        known=set(ratings.loc[ratings.user_id==u,'restaurant_id']); candidates=[(round(predict(full,u,i),6),int(i)) for i in full[0].columns if i not in known]
        top=sorted(candidates,key=lambda p:(-p[0],p[1]))[:5]; assert len(top)==5 and not known.intersection(i for _,i in top)
        rec.extend({'User':u,'Rank':j,'Restaurant':i,'Predicted rating':p} for j,(p,i) in enumerate(top,1))
    expected=[[71,58,56,46,6],[42,68,10,8,59],[1,11,12,13,14]]
    assert [[r['Restaurant'] for r in rec if r['User']==u] for u in [1,2,3]]==expected
    best=max(scores,key=lambda r:r['F1']); skew=train.order_value_inr.skew()
    report=f'''# Part C — Customer intelligence

## 1. Segmentation

{table(ks)}

Choose K=3: WCSS drops by {(1-ks[1]['WCSS']/ks[0]['WCSS']):.1%} from K=2, then only {(1-ks[2]['WCSS']/ks[1]['WCSS']):.1%} from K=3 to 4; Dunn is highest at K=3. Distances are Euclidean on standardised features.

## 2. Profiles and PCA

{table(profiles)}

{table([{'PC':i+1,'Variance ratio':r,'Cumulative':np.cumsum(ratios)[i]} for i,r in enumerate(ratios)])}

Components for 95% variance: {n95}. Variance sum: {ratios.sum():.9f}.

{table([{'Cluster':j,'PC1':c[0],'PC2':c[1]} for j,c in enumerate(coords)])}

PCA is linear and may miss nonlinear behavioural structure. A two-component view discards some variance and does not guarantee preservation of customer distances.

## 3. Anomaly detection

Cleaned orders: {len(orders)}; injected truth present: {y.sum()} of {len(truth)}. Median imputation uses combined cleaned data for this unsupervised task only. Truth is used only for scoring.

{table(scores)}

## 4. Sensitivity

{table(sensitivity)}

Deploy {best['Method']} as the initial basket-review rule because its F1 ({best['F1']:.4f}) is highest among the three primary methods. Part A training order-value skewness is {skew:.4f}, indicating strong right skew. Extreme values can inflate the mean and standard deviation and mask anomalies under a z-score rule; these conditions are present here, although the observed z-score performance shows whether the injected extremes remain detectable. Review flagged baskets rather than automatically rejecting orders; synthetic labels do not establish real-world fraud accuracy.

## 5. Item-based collaborative filtering

Ratings: {len(ratings)}; users: {ratings.user_id.nunique()}; restaurants: {ratings.restaurant_id.nunique()}; sparsity: {sparsity:.6%}. Training ratings: {len(tr)}; test ratings: {len(te)}.

Global mean RMSE: {base:.6f}; item-based RMSE: {rmse:.6f}. Item-based is lower; despite sparse overlaps, positive similarities and user centering capture preference information unavailable to the global mean. Sparse overlap also limits reliable neighbors.

Mean-center observed ratings per user, fill unrated entries with zero for item cosine similarity, use at most ten positive neighbors sorted by similarity then smaller restaurant ID, weight centered ratings by similarity divided by absolute similarity sum. Fall back to user mean, or global training mean for unknown users. No clipping. Evaluation fits only training ratings; recommendations refit all ratings and exclude all known items. Rank by six-decimal prediction then smaller ID.

{table(rec)}

All assertions passed, including reference recommendation IDs.
'''
    Path('reports').mkdir(exist_ok=True); Path('reports/partC_customer_intelligence.md').write_text(report,encoding='utf-8')
    print(table(ks)); print(table(profiles)); print('PCA',ratios,n95); print(table(scores)); print(table(sensitivity)); print('Sparsity',sparsity,'RMSE',base,rmse); print(table(rec)); print('Part C assertions passed.')

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
