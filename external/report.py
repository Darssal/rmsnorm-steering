"""Summarize measured arms and paired uncertainty after the external replication."""
import argparse
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def rate(x):
    return f"{x:.3f}" if x is not None else "undefined"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"RESULTS.md")
    args=parser.parse_args()
    text=["# External replication results", "",
          "Qwen2.5-1.5B-Instruct, FP32, last-token intervention at zero-based block 14 of 28. The local probe and CAA vector were fit on separate canonical-order examples and held fixed across both presentations of every test document.", "",
          "| Task | Option order | Test n | Probe AUC | Clean margin AUC | Clean accuracy | Predicted local negatives | Negative terminal slopes / resolved | Terminal negative AUROC |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    options={"sst":["positive / negative","negative / positive"],
             "news":["sports / business","business / sports"]}
    names={"sst":"SST-2 sentiment","news":"AG News headline"}
    audits=[]
    for task in options:
        for order,opt in zip(("canonical","swapped"),options[task]):
            a=read(args.results/task/f"{order}.json")
            audits.append(a)
            text.append(f"| {names[task]} | {opt} | {a['n']} | {rate(a['probe_auc'])} | {rate(a['clean_auc'])} | {rate(a['clean_accuracy'])} | {a['predicted_negative']} | {a['output_negative']} / {a['n_resolved']} | {rate(a['terminal_negative_auc'])} |")
    text.extend(["","| Task | Terminal sign changes / resolved pairs | Paired flip rate [95% CI] | Clean choice changes / pairs | Swapped − canonical clean AUROC [95% CI] |",
                 "|---|---:|---:|---:|---:|"])
    for task in options:
        paired=read(args.results/task/"paired.json")
        m=paired["metrics"]
        def interval(k):
            x=m[k]
            return f"{x['estimate']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
        text.append(f"| {names[task]} | {paired['terminal_sign_flips']} / {paired['paired_resolved']} | {interval('terminal_sign_flip_rate')} | {paired['paired_n']-paired['same_clean_choice']} / {paired['paired_n']} | {interval('clean_auc_swapped_minus_canonical')} |")
    text.extend(["","## Exploratory rank controls","",
                 "A low predicted local slope, a low clean logit margin and a low probe score were compared as rankings for a negative terminal slope. These control orientations were selected after examining the first sentiment arm. Intervals are paired document bootstrap estimates, without multiplicity correction.","",
                 "| Task | Option order | Geometry AUC | Negative clean margin AUC | Negative probe score AUC | Geometry − clean AUC [95% CI] |",
                 "|---|---|---:|---:|---:|---:|"])
    for task in options:
        for order,opt in zip(("canonical","swapped"),options[task]):
            m=read(args.results/task/f"{order}_controls.json")["metrics"]
            delta=m["geometry_minus_clean"]
            ci=delta["ci"]
            text.append(f"| {names[task]} | {opt} | {rate(m['geometry']['estimate'])} | {rate(m['negative_clean_margin']['estimate'])} | {rate(m['negative_probe_score']['estimate'])} | {rate(delta['estimate'])} [{rate(ci[0])}, {rate(ci[1])}] |")
    text.extend(["","The sign of the clean-margin ranking can reverse between tasks. Reversing a score replaces AUROC by one minus the tabulated value. Choosing the sign on the test labels would give an optimistic performance estimate. The within-label counts and AUROCs are released separately.",""])
    for task in options:
        checks=read(args.results/task/"paired_sensitivity.json")
        first=checks[0]
        tight=next(r for r in checks if r["min_abs_slope"] == .1)
        text.append(f"For {names[task]}, {first['sign_changes_with_unchanged_clean_choice']} of {first['same_clean_choice_n']} resolved pairs with an identical clean label changed the terminal slope sign. Requiring |slope| > 0.1 in both arms left {tight['sign_changes']} flips among {tight['paired_resolved']} resolved pairs.")
    errors=[a["max_abs_local_error"] for a in audits]
    zero=[a["max_abs_cached_full"] for a in audits]
    text+=["",f"Across the four arms the largest local analytic-to-measured scalar error was {max(errors):.2e}. The largest zero-dose cached/full logit-gap discrepancy was {max(zero):.2e}. Every test cohort had 32 items per class. The two orders use the same 64 documents per task. Bootstrap intervals resample paired documents within each corpus class. Per-document outcomes and paired diagnostics are in results/.", "",
           "These endpoints reflect a forced choice at the first generated-token position. Sensitivity to label order can change a document-level intervention response even when the same label is preferred under both presentations. Generalization to new datasets, free generation and other checkpoints requires separate measurement."]
    args.out.write_text("\n".join(text)+"\n")


if __name__=="__main__":
    main()
