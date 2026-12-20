"""Non-destructive chronological city-fairness experiment (global thresholds only)."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from src.features import make_pipeline

GRID = np.arange(5, 96) / 100
TARGET = .80
FN_COST, FP_COST = 120, 15

def artifact_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("models").iterdir() if p.is_file()}

def markdown(df):
    def fmt(v):
        return f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |"] +
        ["| " + " | ".join(fmt(v) for v in row) + " |"
         for row in df.itertuples(index=False, name=None)])

def chronological():
    data = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")],
                     ignore_index=True)
    if not data.order_id.is_unique or data.city.isna().any():
        raise ValueError("Duplicate order IDs or missing city")
    data["order_ts"] = pd.to_datetime(data.order_ts)
    data = data.sort_values(["order_ts", "order_id"], kind="mergesort").reset_index(drop=True)
    a, b = int(.6 * len(data)), int(.8 * len(data))
    # Move a boundary to the start of its timestamp, keeping ties together.
    ts = data.order_ts
    a, b = (int(ts.searchsorted(ts.iloc[k], side="left")) for k in (a,b))
    fit, val, test = data.iloc[:a].copy(), data.iloc[a:b].copy(), data.iloc[b:].copy()
    assert fit.order_ts.max() < val.order_ts.min()
    assert val.order_ts.max() < test.order_ts.min()
    assert set(fit.order_id).isdisjoint(val.order_id)
    assert set(fit.order_id).isdisjoint(test.order_id)
    assert set(val.order_id).isdisjoint(test.order_id)
    return fit, val, test

def div(a,b):
    return float(a/b) if b else np.nan

def groups(part, flags):
    city = part.city.to_numpy()
    y = part.cancelled.to_numpy()
    rows = []
    for name in sorted(set(city)):
        idx = city == name
        f, c = flags[idx], y[idx]
        tp, fp = int((f & (c==1)).sum()), int((f & (c==0)).sum())
        fn, tn = int((~f & (c==1)).sum()), int((~f & (c==0)).sum())
        rows.append(dict(city=name,orders=len(c),positives=tp+fn,flagged=int(f.sum()),
            selection=float(f.mean()),TPR=div(tp,tp+fn),FPR=div(fp,fp+tn),
            precision=div(tp,tp+fp),FP=fp,FN=fn))
    return pd.DataFrame(rows)

def summarize(part, p, t):
    y = part.cancelled.to_numpy()
    flags = np.asarray(p) >= t
    g = groups(part,flags)
    tp, fp = int((flags & (y==1)).sum()), int((flags & (y==0)).sum())
    fn = int((~flags & (y==1)).sum())
    return dict(threshold=float(t),
        selection_ratio=div(g.selection.min(),g.selection.max()),
        parity_gap=float(g.selection.max()-g.selection.min()),
        opportunity_gap=float(g.TPR.max()-g.TPR.min()) if g.TPR.notna().all() else np.nan,
        FPR_gap=float(g.FPR.max()-g.FPR.min()) if g.FPR.notna().all() else np.nan,
        flag_share=float(flags.mean()),recall=div(tp,tp+fn),precision=div(tp,tp+fp),
        cost=1000*(FN_COST*fn+FP_COST*fp)/len(y),FP=fp,FN=fn)

def bootstrap_ratio(part, p, threshold, draws=1000):
    # Conditional descriptive interval: sample orders within each city, fixed fitted model.
    rng = np.random.default_rng(42)
    flag = np.asarray(p) >= threshold
    rates = []
    for city in sorted(part.city.unique()):
        f = flag[part.city.to_numpy()==city]
        rates.append(rng.choice(f,size=(draws,len(f)),replace=True).mean(axis=1))
    rates = np.asarray(rates)
    largest = rates.max(axis=0)
    ratios = np.divide(rates.min(axis=0),largest,out=np.full(draws,np.nan),where=largest>0)
    if np.isfinite(ratios).sum() == 0:
        return np.nan,np.nan
    return tuple(np.nanpercentile(ratios,[2.5,97.5]))

def main():
    before = artifact_hashes()
    fit, val, test = chronological()
    yfit, yval = fit.cancelled.to_numpy(), val.cancelled.to_numpy()
    base = make_pipeline(LogisticRegression(), None, linear=True)
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    fitted, vpred, quality = {}, {}, []
    for method in ["none","sigmoid","isotonic"]:
        model = clone(base) if method == "none" else CalibratedClassifierCV(
            clone(base),method=method,cv=cv)
        model.fit(fit,yfit)
        p = model.predict_proba(val)[:,1]
        fitted[method], vpred[method] = model,p
        quality.append(dict(method=method,val_AP=average_precision_score(yval,p),
                            val_Brier=brier_score_loss(yval,p)))
    quality = pd.DataFrame(quality)
    method = quality.sort_values(["val_Brier","method"]).iloc[0].method
    sweep = pd.DataFrame([dict(method=m,**summarize(val,p,t))
                          for m,p in vpred.items() for t in GRID])
    cost_only = sweep[sweep.method == method].sort_values(["cost","threshold"]).iloc[0]
    # Predeclared experimental safeguards to avoid artificially improving parity
    # by flagging everyone or sacrificing cancellation detection.
    recall_floor = .90 * cost_only.recall
    flag_cap = min(.50, cost_only.flag_share+.10)
    cost_cap = 1.10 * cost_only.cost
    utility = sweep[(sweep.recall >= recall_floor) & (sweep.flag_share >= .01) &
                    (sweep.flag_share <= flag_cap) & (sweep.cost <= cost_cap) &
                    sweep.selection_ratio.notna()]
    feasible = utility[utility.selection_ratio >= TARGET]
    if not feasible.empty:
        chosen = feasible.sort_values(["cost","selection_ratio","method","threshold"],
                                      ascending=[True,False,True,True]).iloc[0]
        status = "Validation target met within utility constraints."
    elif not utility.empty:
        chosen = utility.sort_values(["selection_ratio","cost","method","threshold"],
                                     ascending=[False,True,True,True]).iloc[0]
        status = "No feasible 0.80 candidate; best effort within utility constraints."
    else:
        chosen = cost_only
        status = "No utility-feasible candidate; retain cost-only validation rule."
    rule = json.loads(Path("models/cancel_threshold.json").read_text())
    if rule["model"] != "Logistic":
        raise ValueError("This experiment is defined for the released Logistic configuration.")
    variants = [
        ("Released-style refit","none",float(rule["threshold"])),
        ("Validation cost-only",str(cost_only.method),float(cost_only.threshold)),
        ("Fairness candidate",str(chosen.method),float(chosen.threshold)),
    ]
    # All selection stops here. Evaluate later period only once per frozen rule.
    vrows, trows, city_tables = [], [], []
    for label,m,t in variants:
        p = fitted[m].predict_proba(test)[:,1]
        vrows.append(dict(variant=label,method=m,**summarize(val,vpred[m],t)))
        trow = dict(variant=label,method=m,AP=average_precision_score(test.cancelled,p),
                    Brier=brier_score_loss(test.cancelled,p),**summarize(test,p,t))
        lo,hi = bootstrap_ratio(test,p,t)
        trow.update(ratio_CI_low=lo,ratio_CI_high=hi)
        trows.append(trow)
        city_tables.extend(["### "+label,markdown(groups(test,p>=t))])
    vd,td = pd.DataFrame(vrows),pd.DataFrame(trows)
    out = Path("logs/fairness_optimization"); out.mkdir(parents=True,exist_ok=True)
    sweep.to_csv(out/"validation_sweep.csv",index=False)
    assert before == artifact_hashes(), "Released artifacts changed"
    periods = pd.DataFrame([dict(period=name,orders=len(p),start=p.order_ts.min(),
                                 end=p.order_ts.max(),cancel_rate=p.cancelled.mean())
                            for name,p in [("fit",fit),("validation",val),("test",test)]])
    yr = float(td.iloc[-1].selection_ratio)
    report = [
        "# Supplementary chronological fairness optimization",
        f"Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, NumPy {np.__version__}.",
        "The graded random-split models and thresholds remain untouched. Refit the selected Logistic configuration on the first 60% in chronological order; use the next 20% for calibration evaluation and threshold selection; score the last 20% with frozen choices. Calibration is trained with five stratified folds entirely inside the fit period. The same source dataset was previously used, so this is retrospective rather than fresh prospective validation.",
        "Input SHA256: " + ", ".join(f"{n}: {hashlib.sha256(Path('data',n).read_bytes()).hexdigest()}" for n in ("train.csv","test.csv","restaurants.csv")),
        "## Split",markdown(periods),
        "## Calibration selection (validation only)",markdown(quality),
        "## Selection rules",
        "Cost = INR (120 FN + 15 FP) per 1,000 orders. Choose lowest validation Brier calibration then its lowest-cost threshold (ties lower threshold). Fairness candidate searches all three calibration methods and the 0.05-0.95 grid using one global threshold for every city.",
        f"Predeclared illustrative constraints: selection ratio >= {TARGET:.2f}, recall >= {recall_floor:.6f} (90% of cost-only recall), flag share 0.01-{flag_cap:.6f} (cost-only share +0.10, capped at 50%), cost <= {cost_cap:.2f} (110% of cost-only cost). Among feasible candidates choose minimum cost, then higher ratio, then method and lower threshold. If none meet target choose best ratio among utility-feasible candidates, never tune on test.",
        status,f"Utility-feasible candidates: {len(utility)}; meeting 0.80: {len(feasible)}.",
        "## Validation metrics",markdown(vd),
        "## Later-period test metrics (no retuning)",markdown(td),
        f"Fairness candidate later-period selection ratio: {yr:.6f}; target {'met' if yr>=TARGET else 'not met'}. This is a screen, not a guarantee of fairness.",
        "## Test metrics by city",*city_tables,
        "Ratio = smallest / largest city flag rate; parity gap and opportunity gap are max minus min of flag rates and TPR respectively. Zero-denominator rates are undefined (NaN). The conditional bootstrap interval uses 1,000 within-city resamples of orders, fixed fitted model; it does not account for model fitting uncertainty or repeated customers.",
        "City is a monitoring group, not proof of a legally protected attribute. Selection rate differences may reflect base-rate differences; review false positives, false negatives, human contact burden and the city sample sizes. Do not select a release merely to clear 0.80. The utility constraints are supplementary experimental choices, not assignment or legal standards. Confirm on newly collected future data and review with operations before promotion.",
        "Released artifact hashes unchanged: PASS. No threshold or model overwritten. Full validation sweep saved in ignored logs/fairness_optimization.",
    ]
    Path("reports/partE_fairness_optimization.md").write_text("\n\n".join(report)+"\n",encoding="utf-8")
    print(status)
    print("Validation:",vd.to_string(index=False))
    print("Test:",td.to_string(index=False))
    print("PASS: released artifact hashes unchanged")
    print("Evidence: reports/partE_fairness_optimization.md")

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
