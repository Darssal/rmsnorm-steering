"""Item-level uncertainty for the fixed primary steering vector."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, norm

def wilson(success, total):
    if not total: return None
    z=norm.ppf(.975); p=success/total
    shift=(p+z*z/(2*total))/(1+z*z/total)
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total**2))/(1+z*z/total)
    return [max(0.,shift-half),min(1.,shift+half)]

def spearman(x,y):
    a,b=rankdata(x),rankdata(y)
    return float(np.corrcoef(a,b)[0,1])

def auc(x,y):
    n1=y.sum(); n0=len(y)-n1
    if n1==0 or n0==0: return np.nan
    return float((rankdata(x)[y].sum()-n1*(n1+1)/2)/(n1*n0))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base",type=Path,default=Path("results"))
    args=ap.parse_args()
    for path in args.base.glob("*/*/rows.csv"):
        rows=list(csv.DictReader(path.open()))
        selected=[r for r in rows if float(r["t"])==0.]
        x=np.array([(float(r["b"])*(1+float(r["q"]))-float(r["a"])*float(r["u"]))/(1+float(r["q"]))**1.5 for r in selected])
        def gaps(t):
            return np.array([float(r["logit_gap"]) for r in rows if float(r["t"])==t])
        y=(gaps(.001)-gaps(-.001))/.002
        labels=np.array([int(r["label"]) for r in selected])
        keep=abs(y)>.001
        rng=np.random.default_rng(18704)
        strata=[np.flatnonzero(labels==k) for k in [0,1]]
        stats=[]
        for _ in range(2000):
            idx=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]); good=idx[keep[idx]]
            stats.append((spearman(x[idx],y[idx]),auc(-x[good],y[good]<0),auc(gaps(0)[idx],labels[idx]==1)))
        bounds=np.nanquantile(stats,[.025,.975],axis=0).T
        result=dict(bootstrap_replicates=2000,bootstrap_seed=18704,
                    local_negative_wilson95=wilson(sum(x<0),len(x)),
                    terminal_negative_wilson95=wilson(sum(y[keep]<0),sum(keep)),
                    slope_spearman_ci95=bounds[0].tolist(),
                    slope_negative_auroc_ci95=bounds[1].tolist(),
                    clean_logit_auroc_ci95=bounds[2].tolist(),
                    central_vs_forward_sign_agreement_at_pt05=float(np.mean((y[keep]<0)==((gaps(.05)-gaps(0))[keep]<0))))
        (path.parent/"uncertainty.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
