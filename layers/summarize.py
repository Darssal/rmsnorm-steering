"""Build the layer audit report from the per-model CSV and midpoint checks."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
records = []
matches = []
for model in ("smol","qwen"):
    with (root/f"{model}_summary.csv").open() as f:
        records.extend(csv.DictReader(f))
    with (root/f"{model}_checks.json").open() as f:
        matches.extend(json.load(f))
primary = [x for x in records if x["k_per_class"]=="16"]
assert len(records)==48 and len(primary)==16
assert all(sum(int(x[tag]) for tag in ("decrease","dip","peak","increase"))==int(x["n_test"]) for x in records)
main_hits = sum(int(x["decrease"])+int(x["dip"]) for x in primary)
main_eligible = sum(int(x["plane_pass"]) for x in primary)
all_hits = sum(int(x["decrease"])+int(x["dip"]) for x in records)
all_eligible = sum(int(x["plane_pass"]) for x in records)
assert len(matches)==4 and all(x.get("phase_counts_match") for x in matches)
prose = [
    "# Layer checks", "",
    f"The 16 primary settings yielded {main_hits} local declines and {main_eligible} plane-energy passes. There were {all_hits} declines and {all_eligible} passes across all 48 settings. The models and layers reuse 256 distinct test documents.", "",
    "| Model | Task | Block | Probe AUROC | Angle (degrees) | Passes / 128 | Max. energy | Min. threshold | Decrease | Dip | Peak | Increase |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for row in primary:
    fields=[row["model"], row["task"], row["layer"], f"{float(row['probe_auc']):.3f}",
            f"{float(row['theta_deg']):.2f}",row["plane_pass"],f"{float(row['energy_max']):.4f}",
            f"{float(row['threshold_min']):.4f}",row["decrease"],row["dip"],row["peak"],row["increase"]]
    prose.append("| "+" | ".join(fields)+" |")
(root/"RESULTS.md").write_text("\n".join(prose)+"\n",encoding="utf8",newline="\n")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

fig, axes = plt.subplots(2,2,figsize=(7.4,4.8),sharey=True)
for axis, (model, task) in zip(axes.flat, [(m,t) for m in ("smol","qwen") for t in ("sst","news")]):
    cells = sorted((r for r in primary if r["model"]==model and r["task"]==task),key=lambda r:int(r["layer"]))
    where = list(range(len(cells)))
    layer_names = [r["layer"] for r in cells]
    measured = [float(r["energy_max"]) for r in cells]
    required = [float(r["threshold_min"]) for r in cells]
    axis.plot(where,required,"o--",color="#963d2e",lw=1.5,ms=4)
    axis.plot(where,measured,"s-",color="#186684",lw=1.8,ms=4)
    axis.set_xticks(where,layer_names)
    axis.spines[['top','right']].set_visible(False)
    axis.grid(axis="y",alpha=.2)
    mname={"smol":"SmolLM2-135M","qwen":"Qwen2.5-0.5B"}[model]
    tname={"sst":"Sentiment","news":"News topic"}[task]
    axis.set_title(f"{mname}  ·  {tname}",loc="left",fontsize=10)
for ax in axes[:,0]:
    ax.set_ylabel("Fraction of energy")
for ax in axes[-1]:
    ax.set_xlabel("Block index")
fig.legend(handles=[
    Line2D([0],[0],color="#963d2e",ls="--",marker="o",label="Lowest necessary threshold"),
    Line2D([0],[0],color="#186684",marker="s",label="Highest observed plane energy"),
],loc="upper center",frameon=False,ncol=2,fontsize=9)
fig.subplots_adjust(left=.11,right=.98,bottom=.10,top=.83,hspace=.52,wspace=.13)
fig.savefig(root/"plane_energy.pdf",bbox_inches="tight")
plt.close(fig)
