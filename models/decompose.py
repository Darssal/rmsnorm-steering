"""Describe radial and tangential contributions to measured endpoint derivatives."""
import argparse
import json
from pathlib import Path

import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path("results"))
    args=ap.parse_args()
    for path in sorted((args.cache/"measured").glob("*/*/output_gradient.npy")):
        g=np.load(path).astype(float)
        f=np.load(path.parent/"vectors.npz")
        h=f["h"][f["test"]].astype(float)
        r=np.linalg.norm(h,axis=-1)
        x=h/r[:,None]
        v,c=f["v"],f["c"]
        a,u=x@c,x@v
        q=h.shape[1]*f["norm_epsilon"]/r**2
        full=r*(g@v)
        radial=r*(g*x).sum(axis=1)*u
        tangent=full-radial
        local_grad=c[None,:]-a[:,None]*x/(1+q[:,None])
        cos=(local_grad*g).sum(axis=1)/np.linalg.norm(local_grad,axis=1)/np.linalg.norm(g,axis=1)
        keep=(abs(full)>.001)&(abs(tangent)>.001)
        valid=(abs(tangent)+abs(radial))>1e-12
        summary=dict(test_n=len(h),resolved_both=int(sum(keep)),
                     signs_changed_by_tangent_projection=int(sum((full[keep]>0)!=(tangent[keep]>0))),
                     tangent_negative=int(sum(tangent[keep]<0)),
                     median_radial_abs_fraction=float(np.median((abs(radial)/(abs(radial)+abs(tangent)))[valid])),
                     median_gradient_cosine=float(np.median(cos)),gradient_cosine_iqr=np.quantile(cos,[.25,.75]).tolist())
        out=args.output/path.parent.parent.name/path.parent.name/"decomposition.json"
        out.write_text(json.dumps(summary,indent=2)+"\n")
        print(out, summary)

if __name__=="__main__": main()
