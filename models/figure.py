"""Main held-out local vs terminal response figure."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base",type=Path,default=Path("results"))
    args=ap.parse_args()
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),layout="constrained")
    for ax,(model,display,task,concept) in zip(axes.flat,[
        ("smol","SmolLM2","sst","SST"),("smol","SmolLM2","news","AG News"),
        ("qwen","Qwen2.5","sst","SST"),("qwen","Qwen2.5","news","AG News")]):
        root=args.base/model/task
        with (root/"rows.csv").open() as f:
            rows=list(csv.DictReader(f))
        gap=lambda t: np.array([float(r["logit_gap"]) for r in rows if float(r["t"])==t])
        clean=[r for r in rows if float(r["t"])==0]
        x=np.array([(float(r["b"])*(1+float(r["q"]))-float(r["a"])*float(r["u"]))/(1+float(r["q"]))**1.5 for r in clean])
        y=(gap(.001)-gap(-.001))/.002
        js=json.loads((root/"summary.json").read_text())
        ax.axhline(0,linewidth=.8,color="#59636b",zorder=1)
        ax.scatter(x,y,s=12,c=np.where(y<0,"#c34829","#157896"),alpha=.68,
                   linewidths=.25,edgecolors="white",rasterized=True)
        ax.set_title(f"{display} · {concept}    ρ = {js['output_spearman']:.2f}",fontsize=10)
        ax.tick_params(labelsize=8)
        for spine in ["right","top"]:ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#a9afb2");ax.spines["bottom"].set_color("#a9afb2")
    fig.supxlabel("Analytic local probe slope per unit relative dose",fontsize=10)
    fig.supylabel("Measured terminal logit-margin slope",fontsize=10)
    fig.savefig(args.base/"local_vs_terminal.pdf",dpi=300)
    fig.savefig(args.base/"local_vs_terminal.png",dpi=220)
if __name__=="__main__":main()
