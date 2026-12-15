import numpy as np, pandas as pd
from scipy.stats import ks_2samp
NUM=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
def psi(ref, actual, bins=10):
 edges=np.unique(np.quantile(ref.dropna(),np.linspace(0,1,bins+1))); edges[0]-=1e-9; edges[-1]+=1e-9
 a,_=np.histogram(actual.dropna(),edges); e,_=np.histogram(ref.dropna(),edges); aa=(a/a.sum()+1e-4); ee=(e/e.sum()+1e-4); return float(np.sum((aa-ee)*np.log(aa/ee))),len(edges)-1
def compare(ref, actual):
 rows=[]
 for c in NUM:
  p,b=psi(ref[c],actual[c]); rows.append({'feature':c,'KS':ks_2samp(ref[c].dropna(),actual[c].dropna()).pvalue,'PSI':p,'bins':b,'status':'no drift' if p<.1 else 'monitor' if p<=.2 else 'significant drift'})
 cats=['clear','rain','heavy_rain','missing']; a=ref.weather.fillna('missing').value_counts(normalize=True).reindex(cats,fill_value=0); b=actual.weather.fillna('missing').value_counts(normalize=True).reindex(cats,fill_value=0); p=float(((b+1e-4)-(a+1e-4))*np.log((b+1e-4)/(a+1e-4))).sum(); rows.append({'feature':'weather','KS':np.nan,'PSI':p,'bins':4,'status':'no drift' if p<.1 else 'monitor' if p<=.2 else 'significant drift'}); return pd.DataFrame(rows)
