"""Exploratory redundancy control: duplicating a standardized feature halves its effective ridge penalty."""
import argparse
import json
from pathlib import Path
import numpy as np

from evaluate import HERE, MODELS, auc, fit, loss, read, score


def run(cal, arms):
    MODELS["duplicated_clean"]=["clean_margin","clean_margin"]
    valid=np.flatnonzero(abs(cal["terminal_fd_slope"])>.001)
    fitted=fit(cal,valid)
    if fitted is None:
        return dict(status="degenerate calibration outcome")
    out={}
    for order,d in arms.items():
        idx=np.flatnonzero(abs(d["terminal_fd_slope"])>.001)
        yy=d["terminal_fd_slope"][idx]<0
        true=d["y"][idx].astype(bool)
        logits={k:score(d,fitted,k)[idx] for k in ("clean","combined","duplicated_clean")}
        l={k:float(loss(v,yy)) for k,v in logits.items()}
        a={k:float(auc(v,yy)) for k,v in logits.items()}
        rng=np.random.default_rng(68131)
        n=len(idx)
        ix=np.arange(n)
        draws=np.column_stack([rng.choice(ix[true],(2000,int(sum(true))),replace=True),
                               rng.choice(ix[~true],(2000,int(sum(~true))),replace=True)])
        delta=np.logaddexp(0,logits["combined"])-yy*logits["combined"]-np.logaddexp(0,logits["duplicated_clean"])+yy*logits["duplicated_clean"]
        out[order]=dict(n=n,loss=l,auroc=a,combined_minus_duplicated_clean_loss=float(delta.mean()),
              paired_ci=np.percentile(delta[draws].mean(axis=1),[2.5,97.5]).tolist())
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration",type=Path,default=HERE)
    ap.add_argument("--external-results",type=Path,default=HERE.parent/"results")
    ap.add_argument("--out",type=Path,default=HERE)
    ap.add_argument("--task",action="append",choices=("sst","news"))
    args=ap.parse_args()
    for task in args.task or ("sst","news"):
        cal=read(args.calibration/(task+"_outcomes.csv"))
        arms={o:read(args.external_results/task/(o+".csv")) for o in ("canonical","swapped")}
        (args.out/(task+"_redundancy.json")).write_text(json.dumps(run(cal,arms),indent=2,allow_nan=False)+"\n")

