"""Exploratory rank controls for the four measured prompt orders."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def auc(s,y):
    if not y.any() or y.all():
        return np.nan
    d=s[y,None]-s[~y]
    return ((d>0).sum()+.5*(d==0).sum())/d.size


def analyze(rows):
    col=lambda name:np.array([float(r[name]) for r in rows])
    terminal=col("terminal_fd_slope")
    good=abs(terminal)>.001
    y=terminal[good]<0
    label=col("y")[good].astype(bool)
    scores=[-col(k)[good] for k in ("local_pred_slope","clean_margin","probe_score")]
    def get(ix):
        a,b,c=[auc(s[ix],y[ix]) for s in scores]
        return [a,b,c,a-b,a-c]
    ix=np.arange(len(y))
    point=get(ix)
    rng=np.random.default_rng(9417)
    obs=[]
    for j in range(2000):
        repl=np.r_[rng.choice(ix[label],sum(label),replace=True),
                   rng.choice(ix[~label],sum(~label),replace=True)]
        obs.append(get(repl))
    samples=np.array(obs)
    def finite(v):
        return float(v) if np.isfinite(v) else None
    fields=("geometry","negative_clean_margin","negative_probe_score","geometry_minus_clean","geometry_minus_probe")
    estimates={}
    for i,k in enumerate(fields):
        defined=np.isfinite(samples[:,i])
        ci=np.percentile(samples[defined,i],[2.5,97.5]).tolist() if defined.any() else [None,None]
        estimates[k]=dict(estimate=finite(point[i]),ci=ci,defined_resamples=int(defined.sum()))
    strata={}
    for j in (0,1):
        mask=label==j
        strata[j]=dict(n=int(sum(mask)),negative=int(sum(y[mask])),
                   geometry_auc=finite(auc(scores[0][mask],y[mask])),
                   clean_auc=finite(auc(scores[1][mask],y[mask])))
    return dict(resolved_n=int(sum(good)),negative=int(sum(y)),metrics=estimates,within_true_class=strata)


def paired_checks(a, b):
    assert [r["sha256"] for r in a] == [r["sha256"] for r in b]
    v=lambda rows,k:np.array([float(r[k]) for r in rows])
    x,z=v(a,"terminal_fd_slope"),v(b,"terminal_fd_slope")
    unchanged=v(a,"clean_margin")*v(b,"clean_margin")>0
    strict_sign_change=x*z<0
    table=[]
    for threshold in (.001,.01,.1,.5,1.):
        resolved=(abs(x)>threshold)&(abs(z)>threshold)
        flips=resolved&strict_sign_change
        table.append(dict(min_abs_slope=threshold,paired_resolved=int(resolved.sum()),
                          sign_changes=int(flips.sum()),same_clean_choice_n=int((resolved&unchanged).sum()),
                          sign_changes_with_unchanged_clean_choice=int((flips&unchanged).sum())))
    return table


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    args=ap.parse_args()
    for path in sorted(args.results.glob("*/*.csv")):
        with path.open() as f:
            d=analyze(list(csv.DictReader(f)))
        path.with_name(path.stem+"_controls.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    for path in sorted(args.results.glob("*/paired.json")):
        with (path.parent/"canonical.csv").open() as f:
            a=list(csv.DictReader(f))
        with (path.parent/"swapped.csv").open() as f:
            b=list(csv.DictReader(f))
        path.with_name("paired_sensitivity.json").write_text(json.dumps(paired_checks(a,b),indent=2)+"\n")


if __name__=="__main__":
    main()

