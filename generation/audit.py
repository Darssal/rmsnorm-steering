"""Check stored traces and replay deterministic moment identities, without reading text into a scorer."""
import argparse
import collections
import csv
import json
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).parent)
    args=ap.parse_args();root=args.root
    config=json.loads((root/"config.json").read_text())
    b=config["b"];test=list(csv.DictReader((root/"splits.csv").open()))
    expected=[r["sha256"] for r in test if r["role"]=="test"]
    assert len(expected)==128 and len(set(expected))==128
    rows=[json.loads(r) for r in (root/"outputs.jsonl").open()]
    assert len(rows)==384
    keyed={(r["prompt_id"],r["arm"]):r for r in rows}
    residuals=[]
    max_local_error=collections.defaultdict(float)
    clean_first_delta=0.
    for pid in expected:
        arms={a:keyed[pid,a] for a in ["native","clean","frozen"]}
        for a,r in arms.items():
            steps=r["steps"]
            assert len(steps)==r["evaluated_steps"] and len(steps)<=32
            assert len(r["generated_token_ids"])==r["n_tokens"]
            if r["stop_reason"]=="eos":
                assert steps[-1]["selected_id"] in [151643,151645] and r["n_tokens"]+1==len(steps)
            else:
                assert r["stop_reason"]=="token_budget" and r["n_tokens"]==len(steps)==32
            assert [s["step"] for s in steps]==list(range(len(steps)))
            assert [s["selected_id"] for s in steps[:r["n_tokens"]]]==r["generated_token_ids"]
            assert sum(s["slope"]<0 for s in steps)==r["local_negative_steps"]
            assert sum(s["local_post"]<s["local_pre"] for s in steps)==r["actual_finite_negative_steps"]
            for s in steps:
                x,u,q=s["a"],s["u"],s["q"]
                slope=(b*(1+q)-x*u)/(1+q)**1.5
                residuals.append(abs(slope-s["slope"]))
                t=0 if a=="clean" else .25
                den=1+q if a=="frozen" else 1+q+2*u*t+t*t
                pred=(x+b*t)/np.sqrt(den)
                assert abs(pred-s["analytic_post"])<1.e-10
                max_local_error[a]=max(max_local_error[a],abs(pred-s["local_post"]))
            first=r["steps"][0]
            for key in ["a","u","q","local_pre"]:
                clean_first_delta=max(clean_first_delta,abs(first[key]-arms["clean"]["steps"][0][key]))
    assert clean_first_delta<1.e-7
    assert max(residuals)<1.e-10
    report={"n_unique_prompts":len(expected),"n_trajectories":len(rows),"n_steps":len(residuals),
            "max_recomputed_slope_error":max(residuals),"max_first_state_difference_across_arms":clean_first_delta,
            "max_rounded_local_score_error":dict(max_local_error)}
    (root/"trace_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
if __name__=="__main__":main()
