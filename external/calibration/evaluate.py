"""Fit shared-penalty classifiers on canonical calibration data, score saved held-out arms."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
MODELS = {"clean":["clean_margin"],"geometry":["local_pred_slope"],
          "combined":["clean_margin","local_pred_slope"]}


def read(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    return {k:(np.array([r[k] for r in rows],dtype=str) if k=="sha256"
               else np.array([float(r[k]) for r in rows])) for k in rows[0]}


def auc(s,y):
    if not y.any() or y.all():
        return np.nan
    d=s[y,None]-s[~y]
    return ((d>0).sum()+.5*(d==0).sum())/d.size


def loss(score,y):
    return np.mean(np.logaddexp(0.,score)-y*score)


def safe(x):
    return float(x) if np.isfinite(x) else None


def zmat(data,columns):
    return np.column_stack([data[k] for k in columns])


def fit(data,idx):
    # A unit-intercept Bernoulli likelihood, with a fixed L2 penalty on slopes only.
    y=data["terminal_fd_slope"][idx]<0
    if not y.any() or y.all():
        return None
    coefficients={}
    for key,columns in MODELS.items():
        X=zmat(data,columns)[idx]
        mean,std=X.mean(0),X.std(0)
        std=np.where(std>0,std,1.)
        X=np.c_[np.ones(len(idx)),(X-mean)/std]
        theta=np.zeros(X.shape[1])
        reg=np.r_[0.,np.repeat(.05,X.shape[1]-1)]
        for step in range(64):
            p=expit(X@theta)
            grad=X.T@(p-y)/len(y)+reg*theta
            if np.max(abs(grad))<1.e-10:
                break
            H=(X.T*(p*(1-p)))@X/len(y)+np.diag(reg)
            theta-=np.linalg.solve(H,grad)
        assert np.max(abs(grad))<1.e-9
        coefficients[key]=dict(features=columns,mean=mean.tolist(),std=std.tolist(),
                               theta=theta.tolist(),newton_iterations=step,gradient_linf=float(max(abs(grad))))
    return coefficients


def score(data,fitted,key):
    f=fitted[key]
    X=(zmat(data,f["features"])-f["mean"])/f["std"]
    t=np.asarray(f["theta"])
    return t[0]+X@t[1:]


def group(scores,logits,data,idx):
    take=idx[abs(data["terminal_fd_slope"][idx])>.001]
    y=data["terminal_fd_slope"][take]<0
    return dict(n=len(idx),resolved_n=len(take),negative=int(sum(y)),auroc={k:safe(auc(s[take],y)) for k,s in scores.items()},
                log_loss={k:float(loss(v[take],y)) if len(y) else None for k,v in logits.items()})


def analyze(cal,arms,reps):
    N=len(cal["y"])
    train=np.flatnonzero(abs(cal["terminal_fd_slope"])>.001)
    fit_params=fit(cal,train)
    result=dict(calibration_n=N,calibration_resolved_n=len(train),
                calibration_negative=int(sum(cal["terminal_fd_slope"][train]<0)),coefficients=fit_params)
    if fit_params is None:
        result["status"]="degenerate calibration target"
        return result,[]
    result["status"]="measured"
    result["arms"]={}
    predictions=[]
    n=len(arms["canonical"]["y"])
    g=arms["canonical"]["y"].astype(bool)
    assert np.array_equal(arms["canonical"]["sha256"],arms["swapped"]["sha256"])
    rng=np.random.default_rng(68131)
    ix=np.arange(n)
    boot=np.column_stack([rng.choice(ix[g],(reps,int(sum(g))),replace=True),
                          rng.choice(ix[~g],(reps,int(sum(~g))),replace=True)])
    for order,data in arms.items():
        logits={k:score(data,fit_params,k) for k in MODELS}
        scores={**logits,"label_free_geometry":-data["local_pred_slope"]}
        summary=group(scores,logits,data,ix)
        summary["by_true_class"]={str(i):group(scores,logits,data,ix[data["y"]==i]) for i in [0,1]}
        tests=[]
        for draw in boot:
            draw=draw[abs(data["terminal_fd_slope"][draw])>.001]
            actual=data["terminal_fd_slope"][draw]<0
            ac=auc(logits["combined"][draw],actual)
            ab=auc(logits["clean"][draw],actual)
            tests.append([ac-ab,
                          loss(logits["combined"][draw],actual)-loss(logits["clean"][draw],actual)])
        tests=np.array(tests)
        for i,key in enumerate(["auroc","log_loss"]):
            good=np.isfinite(tests[:,i])
            estimate=None if any(summary[key][v] is None for v in ["combined","clean"]) else summary[key]["combined"]-summary[key]["clean"]
            summary[key+"_combined_minus_clean"]=dict(estimate=estimate,
                      ci=np.percentile(tests[good,i],[2.5,97.5]).tolist() if good.any() else [None,None],
                      valid_boot_replicates=int(sum(good)))
        result["arms"][order]=summary
        for j in ix:
            predictions.append(dict(order=order,sha256=data["sha256"][j],true_class=int(data["y"][j]),
                         terminal_slope=data["terminal_fd_slope"][j],**{k+"_prob":expit(v[j]) for k,v in logits.items()}))
    return result,predictions


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration",type=Path,default=HERE)
    ap.add_argument("--external-results",type=Path,default=HERE.parent/"results")
    ap.add_argument("--out",type=Path,default=HERE)
    ap.add_argument("--task",choices=("sst","news"),action="append")
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for task in a.task or ["sst","news"]:
        cal=read(a.calibration/f"{task}_outcomes.csv")
        arms={order:read(a.external_results/task/(order+".csv")) for order in ("canonical","swapped")}
        assert not set(cal["sha256"]) & set(arms["canonical"]["sha256"])
        result,rows=analyze(cal,arms,2000)
        (a.out/f"{task}_evaluation.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        if rows:
            with (a.out/f"{task}_predictions.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__=="__main__":
    main()

