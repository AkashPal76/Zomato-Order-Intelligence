from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    MISSING,
    clean_orders,
    flag_outliers,
    impute_train_test,
    snapshot,
)

SEED = 42

def table(df):
    return df.to_markdown(index=False, floatfmt=".6g")

def main():
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    clean = clean_orders(raw)
    audit = clean.attrs["audit"]
    train, test = train_test_split(clean, test_size=.2, random_state=SEED, stratify=clean.cancelled)
    train, test = flag_outliers(train, test)
    ti, vi = impute_train_test(train, test)
    for name, df in [("train",train),("test",test),("train_imputed",ti),("test_imputed",vi)]:
        df.to_csv(f"data/{name}.csv", index=False)
    audit += [snapshot("5. Flag outliers (both sets)", pd.concat([train,test])), snapshot("6. Impute (both sets)", pd.concat([ti,vi]))]
    out = ["# Part A — Data audit", "## Cleaning log", table(pd.DataFrame(audit, columns=["Step","Rows","Missing cells"])), "All cleaning assertions passed. Split stratified by cancelled, seed 42. All subsequent fitted statistics and exploratory tests use training data only; test counts are descriptive checks.", table(pd.DataFrame([[name,len(df),int(df.is_value_outlier.sum()),df.cancelled.mean()] for name,df in [("Train",train),("Test",test)]],columns=["Split","Rows","Flagged","Cancellation rate"]))]
    q1,q3=train.order_value_inr.quantile([.25,.75]); out.append(f"Training IQR fences: {q1-1.5*(q3-q1):.3f}, {q3+1.5*(q3-q1):.3f}. Extreme baskets retained.")
    out.append(table(pd.DataFrame([(c,(train[c].mode().iloc[0] if c=="weather" else train[c].median())) for c in MISSING],columns=["Imputed column","Training fill value"])))
    merged = ti.merge(pd.read_csv("data/restaurants.csv"),on="restaurant_id",how="left",indicator="_merge_restaurant",validate="many_to_one").merge(pd.read_csv("data/customers.csv").drop(columns="city"),on="customer_id",how="left",indicator="_merge_customer",validate="many_to_one")
    assert not merged._merge_restaurant.eq("left_only").any() and not merged._merge_customer.eq("left_only").any()
    groups=merged.groupby(["city","weather"]).agg(mean_eta=("delivery_time_min","mean"),orders=("order_id","size"),cancel_rate=("cancelled","mean"))
    city_pct=merged.assign(late=merged.delivery_time_min.gt(60)).groupby("city").late.mean()*100
    cities=sorted(merged.city.unique()); weather=sorted(merged.weather.unique())
    y=merged.delivery_time_min.to_numpy(); c=merged.city.to_numpy(); w=merged.weather.to_numpy()
    cm=c[:,None]==np.array(cities); wm=w[:,None]==np.array(weather)
    masks=cm[:,:,None]&wm[:,None,:]
    matrix=(masks*y[:,None,None]).sum(axis=0)/masks.sum(axis=0)
    pct=(cm*(y[:,None]>60)).sum(axis=0)/cm.sum(axis=0)*100
    expected=groups.mean_eta.unstack().loc[cities,weather].to_numpy()
    diff=max(np.abs(matrix-expected).max(),np.abs(pct-city_pct.loc[cities].to_numpy()).max())
    assert diff<=1e-6
    out += ["## Joins and NumPy verification", "Both joins have zero unmatched rows.",table(groups.reset_index()),table(city_pct.rename("Percent above 60").reset_index()),table(pd.DataFrame(matrix,index=cities,columns=weather).rename_axis("city").reset_index()),f"Maximum absolute difference: {diff:.12g}"]
    out += ["## Exploratory statistics",table(pd.DataFrame([[col,ti[col].skew(),np.log(ti[col]).skew()] for col in ["delivery_time_min","order_value_inr"]],columns=["Column","Skew","Log skew"]))]
    corr=ti.select_dtypes(include="number").corr().delivery_time_min.drop(["delivery_time_min","order_id","customer_id","restaurant_id","cancelled","refund_issued"]).dropna(); corr=corr.loc[corr.abs().sort_values(ascending=False).index].head(3)
    out.append(table(corr.rename("Pearson r").rename_axis("Feature").reset_index()))
    dedup=raw.drop_duplicates(); invalid=(dedup["items"]==0)|(dedup.distance_km<0); missing=dedup[MISSING].isna().any(axis=1)|dedup.weather.eq("NA"); inconsistent=dedup.city.ne(dedup.city.str.strip().str.title().replace("Bangalore","Bengaluru"))|dedup.order_ts.str.contains("/")|dedup.order_value_inr.astype(str).str.contains("INR")
    out += ["## Data quality (raw unique rows; overlapping defects counted once per dimension)",table(pd.DataFrame([["Accuracy","Impossible items/distance",invalid.sum(),"4"],["Completeness","Missing cells or NA weather",missing.sum(),"2 and imputation"],["Consistency","City, date or currency format",inconsistent.sum(),"2–3"],["Timeliness","Outside stated window",0,"3 and assertion"]],columns=["Dimension","Defect","Affected rows","Step"]))]
    a=ti.loc[ti.weather.eq("clear"),"delivery_time_min"]; b=ti.loc[ti.weather.eq("rain"),"delivery_time_min"]
    sa=stats.shapiro(a.sample(500,random_state=SEED)); sb=stats.shapiro(b.sample(500,random_state=SEED)); normal=sa.pvalue>=.05 and sb.pvalue>=.05
    r=stats.ttest_ind(a,b,equal_var=False) if normal else stats.mannwhitneyu(a,b,alternative="two-sided")
    city_groups=[ti.loc[ti.city.eq(city),"delivery_time_min"] for city in cities]; cr=stats.f_oneway(*city_groups) if normal else stats.kruskal(*city_groups)
    observed=pd.crosstab(ti.payment_mode,ti.cancelled); chi,p,dof,exp=stats.chi2_contingency(observed)
    def decision(p,yes,no): return yes if p<.05 else no
    rows=[["Shapiro clear","Normal distribution","Not normal",sa.statistic,sa.pvalue,decision(sa.pvalue,"Reject normality","Do not reject normality")],["Shapiro rain","Normal distribution","Not normal",sb.statistic,sb.pvalue,decision(sb.pvalue,"Reject normality","Do not reject normality")],["Welch t" if normal else "Mann–Whitney U","Equal means" if normal else "Equal distributions","Different means" if normal else "Different distributions",r.statistic,r.pvalue,decision(r.pvalue,"Weather groups differ; consider weather in ETA planning.","Insufficient evidence of a weather difference.")],["ANOVA" if normal else "Kruskal–Wallis","Equal city means" if normal else "Equal city distributions","At least one differs",cr.statistic,cr.pvalue,decision(cr.pvalue,"Investigate city-specific delivery performance.","Insufficient evidence of city differences.")],["Chi-square","Payment and cancellation independent","Associated",chi,p,decision(p,"Payment mode is associated with cancellation.","Insufficient evidence of association.")]]
    out += ["## Hypothesis tests (alpha = 0.05)","Both Shapiro samples contain 500 training rows. "+("Both pass the normality screen; use Welch t and ANOVA." if normal else "At least one fails the normality screen; use rank-based tests, which do not directly test means."),table(pd.DataFrame(rows,columns=["Test","H0","H1","Statistic","p-value","Decision"])),"Observed frequencies",table(observed.reset_index()),"Expected frequencies",table(pd.DataFrame(exp,index=observed.index,columns=observed.columns).reset_index()),f"Chi-square degrees of freedom: {dof}. Association does not establish causation; confounding may exist."]
    n=len(ti); mean=ti.delivery_time_min.mean(); sd=ti.delivery_time_min.std(ddof=1); margin=1.96*sd/np.sqrt(n)
    out += ["## 95% confidence interval",f"n={n}, mean={mean:.6f}, sample SD={sd:.6f}; interval [{mean-margin:.6f}, {mean+margin:.6f}] minutes using the specified normal approximation.","In repeated sampling, approximately 95% of intervals constructed this way would contain the population mean.","Type I error: conclude clear and rain delivery times differ when the null is true. Type II error: fail to detect a real difference.","## Operational implications", "Consider weather and distance when quoting an ETA. The city comparison alone does not justify a blanket surcharge or delay adjustment, and payment associations do not establish causation."]
    Path("reports/partA_data_audit.md").write_text("\n\n".join(out)+"\n",encoding="utf-8")
    print(f"Cleaned rows: {len(clean)}; train: {len(train)}; test: {len(test)}; missing after imputation: {ti.isna().sum().sum()+vi.isna().sum().sum()}; max NumPy difference: {diff:.12g}")
    print("All Part A assertions passed.")

if __name__ == "__main__": main()
