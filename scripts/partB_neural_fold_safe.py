"""Supplementary challenger; run from repository root, never promote artifacts."""
import copy
import hashlib
import json
import random
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scripts.partB_neural import CancelMLP, dense, logits, metrics
from src.artifacts import load_pipeline

def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("models").iterdir() if p.is_file()}

def main():
    original = hashes()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    a, b = train_test_split(train, test_size=.2, stratify=train.cancelled, random_state=42)
    assert train.order_id.is_unique and test.order_id.is_unique
    assert set(a.order_id).isdisjoint(b.order_id)
    assert set(train.order_id).isdisjoint(test.order_id)
    tree = load_pipeline("models/cancel_pipeline.joblib")
    rule = json.loads(Path("models/cancel_threshold.json").read_text())
    old_rule = json.loads(Path("models/cancel_mlp_threshold.json").read_text())
    # Clone removes all fitted parameters, including restaurant counts.
    pre = clone(tree[:-1]).fit(a, a.cancelled)
    assert pre.named_steps["features"].freq_counts_ == a.restaurant_id.value_counts().to_dict()
    x, v = dense(pre, a), dense(pre, b)
    y = torch.tensor(a.cancelled.to_numpy(), dtype=torch.float32)
    vy = b.cancelled.to_numpy()
    n = x.shape[1]; model = CancelMLP(n)
    count = sum(p.numel() for p in model.parameters())
    assert count == (n*64+64)+(64*32+32)+(32+1)+2*64+2*32
    weight = float((y==0).sum()/(y==1).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5, patience=2)
    loader = DataLoader(TensorDataset(x,y),batch_size=256,shuffle=True,
                        generator=torch.Generator().manual_seed(42),drop_last=len(y)%256==1)
    best, stale, history = -1., 0, []
    for epoch in range(1,61):
        model.train(); total = 0.; seen = 0
        for xb,yb in loader:
            opt.zero_grad(); loss = loss_fn(model(xb),yb); loss.backward(); opt.step()
            total += loss.item()*len(xb); seen += len(xb)
        vp = torch.sigmoid(logits(model,v)).numpy()
        ap = average_precision_score(vy,vp); sched.step(ap)
        history.append(dict(epoch=epoch,loss=total/seen,val_AP=ap,lr=opt.param_groups[0]["lr"]))
        if ap>best:
            best,best_epoch,state,stale=ap,epoch,copy.deepcopy(model.state_dict()),0
        else:
            stale+=1
        if stale>=8: break
    model.load_state_dict(state)
    before = logits(model,v)
    vp = torch.sigmoid(before).numpy()
    grid = np.arange(5,96)/100
    threshold = float(min(grid,key=lambda t:metrics(vy,vp,t)["cost_INR_per_1000"]))
    # Candidate output is deliberately outside the released model directory.
    out = Path("logs/neural_fold_safe"); out.mkdir(parents=True,exist_ok=True)
    joblib.dump(pre,out/"preprocessor.joblib",compress=3)
    torch.save(model.state_dict(),out/"cancel_mlp.pt")
    (out/"threshold.json").write_text(json.dumps(dict(threshold=threshold,input_features=n),indent=2),encoding="utf-8")
    pd.DataFrame(history).to_csv(out/"history.csv",index=False)
    restored = joblib.load(out/"preprocessor.joblib")
    fresh = CancelMLP(n)
    fresh.load_state_dict(torch.load(out/"cancel_mlp.pt",map_location="cpu",weights_only=True))
    delta = (before-logits(fresh,dense(restored,b))).abs().max().item()
    assert delta<=1e-6 and (out/"cancel_mlp.pt").stat().st_size<25_000_000
    # Models, training, early stopping and thresholds fixed before test scoring.
    old = CancelMLP(old_rule["input_features"])
    old.load_state_dict(torch.load("models/cancel_mlp.pt",map_location="cpu",weights_only=True))
    ytest = test.cancelled.to_numpy()
    previous = torch.sigmoid(logits(old,dense(tree[:-1],test))).numpy()
    revised = torch.sigmoid(logits(fresh,dense(restored,test))).numpy()
    rows = pd.DataFrame([
        dict(model=rule["model"],**metrics(ytest,tree.predict_proba(test)[:,1],rule["threshold"])),
        dict(model="MLP assignment reuse",**metrics(ytest,previous,old_rule["threshold"])),
        dict(model="MLP fold-safe",**metrics(ytest,revised,threshold)),
    ])
    assert original == hashes(), "Released model artifacts changed unexpectedly"
    report = [
        "# Supplementary neural validation - fold-safe",
        "Assignment Stage 3 is preserved. This retrospective challenger clones the Stage 2 preprocessing layout but fits restaurant counts, imputation, scaling and encoding on the neural training rows only.",
        f"Train/validation/test: {len(a)}/{len(b)}/{len(test)}; ID disjointness and fit-only restaurant counts: PASS.",
        f"Input features {n}; parameters {count}; best epoch {best_epoch}; stopped {epoch}; validation AP {best:.6f}; validation threshold {threshold:.2f}; reload max logit delta {delta:.9g}.",
        "Threshold chosen on validation at minimum cost (FN=120, FP=15; lowest threshold on ties). Test is the previously reported assignment holdout, not fresh prospective evidence. Weighted MLP probability is not calibrated.",
        rows.to_markdown(index=False,floatfmt=".6f"),
        "Candidate files and training history are saved under logs/neural_fold_safe; all released model and manifest hashes are unchanged. No automatic model promotion.",
    ]
    Path("reports/partB_neural_fold_safe.md").write_text("\n\n".join(report)+"\n",encoding="utf-8")
    print(rows.to_string(index=False))
    print(f"Fold-safe validation AP {best:.6f}; best epoch {best_epoch}; stopped {epoch}; reload delta {delta}")
    print("PASS: training-only frequency counts, disjoint IDs, checkpoint reload, released artifact hashes unchanged.")
    print("Evidence: reports/partB_neural_fold_safe.md")

if __name__ == "__main__":
    main()
