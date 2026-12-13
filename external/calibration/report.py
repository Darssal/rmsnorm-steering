"""Render the supervised calibration readout from measured JSON results."""
from pathlib import Path
import argparse
import json


def fmt(x):
    if x is None:
        return "undefined"
    return f"{x:.5f}" if 0 < abs(x) < .0005 else f"{x:.3f}"


def fmt_delta(stats):
    return f"{fmt(stats['estimate'])} [{fmt(stats['ci'][0])}, {fmt(stats['ci'][1])}]"


def render(data, duplicate):
    text=["# Does local geometry add predictive value beyond the clean logit margin?", "",
          "The raw geometry rule needs no terminal intervention labels. The supervised comparison uses 64 additional canonical-order interventions per task, balanced across true corpus classes, to learn associations with endpoint sign. Each new calibration document receives both signed doses. The underlying probe, CAA direction, target word pair and previous external test cohorts stay fixed. Original test outcomes had already been inspected when this follow-up was specified. The calibration coefficients were learned on new documents and frozen across both test orders.","",
          "| Task | Calibration negative / resolved | Clean-only coefficient | Combined clean / geometry coefficients |",
          "|---|---:|---:|---:|"]
    for task, label in (("sst","SST-2"),("news","AG News")):
        r=data[task]
        if r["coefficients"] is None:
            text.append(f"| {label} | {r['calibration_negative']} / {r['calibration_resolved_n']} | undefined | undefined |")
            continue
        co=r["coefficients"]
        text.append(f"| {label} | {r['calibration_negative']} / {r['calibration_resolved_n']} | {fmt(co['clean']['theta'][1])} | {fmt(co['combined']['theta'][1])} / {fmt(co['combined']['theta'][2])} |")
    text+=["","Positive coefficients mean larger standardized feature values increase predicted terminal-negative probability. The intercepts and training normalization constants are in the evaluation JSON. Each task estimates its own coefficients.","",
           "| Task | Test order | Negative / resolved | Raw geometry AUC | Fitted geometry AUC | Fitted clean AUC | Combined AUC | Paired Δ AUC [95% CI] | Paired Δ log loss [95% CI] |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    stratum=["","## Within true corpus class","",
             "| Task | Order | True class | Negative / resolved | Fitted clean AUC | Combined AUC |",
             "|---|---|---|---:|---:|---:|"]
    classes={"sst":["negative","positive"],"news":["business","sports"]}
    for task,label in (("sst","SST-2"),("news","AG News")):
        for order,s in data[task].get("arms",{}).items():
            a=s["auroc"]
            text.append(f"| {label} | {order} | {s['negative']} / {s['resolved_n']} | {fmt(a['label_free_geometry'])} | {fmt(a['geometry'])} | {fmt(a['clean'])} | {fmt(a['combined'])} | {fmt_delta(s['auroc_combined_minus_clean'])} | {fmt_delta(s['log_loss_combined_minus_clean'])} |")
            for j,st in s["by_true_class"].items():
                stratum.append(f"| {label} | {order} | {classes[task][int(j)]} | {st['negative']} / {st['resolved_n']} | {fmt(st['auroc']['clean'])} | {fmt(st['auroc']['combined'])} |")
    text+=["","Δ denotes combined minus clean-only. Positive AUROC and negative log-loss differences favor adding geometry. Intervals are paired across 2,000 stratified document resamples conditional on the calibration fit. The true corpus class is used to report the stratified readout and does not enter either forecast. Where every response in a class has the same sign, within-class AUROC is undefined. Full log losses, denominator counts and all per-document prediction probabilities are released."]+stratum
    text.extend(["","## Exploratory duplicate-feature control","",
                 "This sensitivity check was added after viewing the sentiment log losses. A model using two identical standardized clean margins has the same parameter count as the combined model. With an L2 penalty it retains the same ranking and halves the effective penalty on the net clean coefficient. This isolates how much of the log-loss change might reflect regularization rather than new information.","",
                 "| Task | Order | Duplicate-clean log loss | Combined log loss | Combined − duplicate [95% CI] |",
                 "|---|---|---:|---:|---:|"])
    for task,label in (("sst","SST-2"),("news","AG News")):
        for order,s in duplicate[task].items():
            if not isinstance(s,dict):
                continue
            ci=s['paired_ci']
            text.append(f"| {label} | {order} | {fmt(s['loss']['duplicated_clean'])} | {fmt(s['loss']['combined'])} | {fmt(s['combined_minus_duplicated_clean_loss'])} [{fmt(ci[0])}, {fmt(ci[1])}] |")
    return "\n".join(text)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path(__file__).parent)
    ap.add_argument("--out",type=Path,default=Path(__file__).parent/"RESULTS.md")
    args=ap.parse_args()
    data={task:json.loads((args.results/(task+"_evaluation.json")).read_text()) for task in ("sst","news")}
    duplicate={task:json.loads((args.results/(task+"_redundancy.json")).read_text()) for task in ("sst","news")}
    args.out.write_text(render(data,duplicate))
