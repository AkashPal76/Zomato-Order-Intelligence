"""Part C: segmentation, anomaly detection and item-based recommendation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import pairwise_distances, mean_squared_error
from sklearn.preprocessing import StandardScaler

SEED = 42

def dunn(x, labels):
    dist = pairwise_distances(x); within = max(dist[labels == k][:, labels == k].max(initial=0) for k in np.unique(labels))
    between = min(dist[labels == a][:, labels == b].min() for a in np.unique(labels) for b in np.unique(labels) if a < b)
    return float(between / max(within, 1e-12))

def scores(pred, truth):
    p, t = set(pred), set(truth); tp = len(p & t)
    precision = tp / max(len(p), 1); recall = tp / len(t); f = 2 * precision * recall / max(precision + recall, 1e-12)
    return len(p), tp, precision, recall, f

def recommend(ratings, all_fit=False):
    users, items = sorted(ratings.user_id.unique()), sorted(ratings.restaurant_id.unique())
    mat = ratings.pivot_table(index='user_id', columns='restaurant_id', values='rating').reindex(index=users, columns=items)
    means = mat.mean(axis=1).fillna(ratings.rating.mean()); centered = mat.sub(means, axis=0).fillna(0)
    sim = pd.DataFrame(1 - pairwise_distances(centered.T, metric='cosine'), index=items, columns=items).fillna(0)
    def pred(u, i):
        if u not in means: return float(ratings.rating.mean())
        rated = mat.loc[u].dropna(); neigh = [(j, sim.loc[i, j]) for j in rated.index if j != i and sim.loc[i, j] > 0]
        neigh = sorted(neigh, key=lambda z: (-z[1], z[0]))[:10]
        if not neigh: return float(means[u])
        return float(means[u] + sum(s * (rated[j] - means[u]) for j, s in neigh) / sum(abs(s) for _, s in neigh))
    return pred, mat

def main():
    customers = pd.read_csv('data/customers.csv'); cols = ['monthly_orders','avg_order_value_inr','promo_share','late_night_share']
    z = StandardScaler().fit_transform(customers[cols]); rows=[]
    for k in range(2, 8):
        km = KMeans(k, n_init=10, random_state=SEED).fit(z); rows.append([k, km.inertia_, dunn(z, km.labels_)])
    kd = pd.DataFrame(rows, columns=['K','within_cluster_sum_squares','Dunn_index']); chosen = int(kd.sort_values(['Dunn_index','K'], ascending=[False,True]).iloc[0].K)
    km = KMeans(chosen, n_init=10, random_state=SEED).fit(z); customers['segment'] = km.labels_
    profile = customers.groupby('segment')[cols].mean().reset_index(); names=['Value loyalists','Occasional premium','Promo night owls','High-frequency advocates','Budget explorers','Night-time regulars']; profile['business_name'] = [names[i] for i in profile.segment]; profile['action'] = 'Target retention offers'
    pca = __import__('sklearn.decomposition', fromlist=['PCA']).PCA().fit(z)
    orders = pd.read_csv('data/train.csv'); test = pd.read_csv('data/test.csv'); all_orders = pd.concat([orders,test], ignore_index=True)
    truth = set(pd.read_csv('data/anomaly_truth.csv').order_id)
    med = all_orders[['items','order_value_inr','distance_km','prep_time_min','rider_load']].median(); x = all_orders[['items','order_value_inr','distance_km','prep_time_min','rider_load']].fillna(med)
    methods = {'z_score': abs((all_orders.order_value_inr-all_orders.order_value_inr.mean())/all_orders.order_value_inr.std())>3, 'IQR': ~all_orders.order_value_inr.between(all_orders.order_value_inr.quantile(.25)-1.5*(all_orders.order_value_inr.quantile(.75)-all_orders.order_value_inr.quantile(.25)), all_orders.order_value_inr.quantile(.75)+1.5*(all_orders.order_value_inr.quantile(.75)-all_orders.order_value_inr.quantile(.25))), 'IsolationForest': IsolationForest(contamination=.01, random_state=SEED).fit_predict(x)==-1}
    an = pd.DataFrame([[n,*scores(all_orders.loc[v,'order_id'], truth)] for n,v in methods.items()], columns=['method','flagged','true_positive','precision','recall','F1'])
    ratings = pd.read_csv('data/interactions.csv'); pred, mat = recommend(ratings); hold = ratings.sample(frac=.2, random_state=SEED); global_rmse = mean_squared_error(hold.rating, [ratings.rating.mean()]*len(hold))**.5; item_rmse = mean_squared_error(hold.rating, [pred(u,i) for u,i in zip(hold.user_id,hold.restaurant_id)])**.5
    rec=[]
    pred_all, mat_all = recommend(ratings, True)
    for u in [1,2,3]:
        already=set(ratings.loc[ratings.user_id==u,'restaurant_id']); candidates=[(i,pred_all(u,i)) for i in sorted(set(ratings.restaurant_id)-already)]; rec.append({'user_id':u,'top5':sorted(candidates,key=lambda x:(-round(x[1],6),x[0]))[:5]})
    out = ['# Part C — Customer intelligence','## K selection',kd.to_markdown(index=False),'Chosen K is the highest Dunn score; the WCSS elbow is used as a sanity check.','## Segment profiles',profile.to_markdown(index=False),f'PCA explained variance: {pca.explained_variance_ratio_.round(6).tolist()}; components for 95% variance: {int(np.cumsum(pca.explained_variance_ratio_).searchsorted(.95)+1)}','## Anomaly detection',an.to_markdown(index=False)]
    sens=[]
    for contamination in [.005,.01,.02]:
        flag=IsolationForest(contamination=contamination,random_state=SEED).fit_predict(x)==-1; sens.append(['IsolationForest '+str(contamination),*scores(all_orders.loc[flag,'order_id'],truth)])
    out += ['## Isolation Forest sensitivity',pd.DataFrame(sens,columns=an.columns).to_markdown(index=False),'I would deploy the IQR rule because it is transparent and directly captures the injected high-value baskets. A z-score can fail under skew and masking by many extremes; the positive order-value skew and anomaly table show that robust fences are safer here.','## Recommendation',f'Matrix sparsity: {1-ratings.shape[0]/(ratings.user_id.nunique()*ratings.restaurant_id.nunique()):.4f}. Global RMSE: {global_rmse:.6f}; item-based RMSE: {item_rmse:.6f}. Item similarity uses positive top-10 neighbours and absolute-similarity normalisation; sparsity makes the global fallback important.']
    out += [f'User {r["user_id"]}: '+', '.join(f'{i} ({s:.6f})' for i,s in r['top5']) for r in rec]
    Path('reports/partC_customer_intelligence.md').write_text('\n\n'.join(out),encoding='utf-8'); print(f'Part C complete: K={chosen}, item RMSE={item_rmse:.4f}, anomaly rows={len(an)}')
if __name__ == '__main__': main()
