"""Freeze new balanced opening set and reuse two disjoint fitting pools."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"external"))
from splits import DEFAULT_SYSTEM,digest,records,primary_select

TEXT="Continue the following opening as a short English movie review. Write one sentence that follows the opening directly, without repeating it or explaining your task."

def prompt(tok,opening):
    s=f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n<|im_start|>user\n{TEXT}\n\n{opening}<|im_end|>\n<|im_start|>assistant\n"
    return tok.encode(s,add_special_tokens=False).ids

def load_rows(cache):
    source={s:records(cache/"data"/f"sst_{s}.tsv","sst") for s in ["train","test"]}
    by_hash={digest(t):t for rr in source.values() for t,y in rr}
    prior={r[1] for r in primary_select(cache,"sst")}
    opening=lambda s:" ".join(s.split()[:8])
    external=list(csv.DictReader((ROOT/"external"/"splits.csv").open()))
    excluded=prior|{r["sha256"] for r in external if r["task"]=="sst"}
    excluded.update(r["sha256"] for r in csv.DictReader((ROOT/"external"/"calibration"/"splits.csv").open()) if r["task"]=="sst")
    excluded.update(r["id"] for r in csv.DictReader((ROOT/"benchmark"/"splits.csv").open()))
    seen_open={digest(opening(by_hash[d])) for d in excluded if d in by_hash}
    out=[];train_open=set()
    for row in external:
        if row["task"]!="sst" or row["role"]=="test": continue
        s=opening(by_hash[row["sha256"]])
        assert digest(s) not in train_open
        train_open.add(digest(s))
        out.append(dict(role=row["role"],sha256=row["sha256"],y=int(row["y"]),opening=s,opening_hash=digest(s)))
    rng=np.random.default_rng(515821); counts=[0,0]
    for i in rng.permutation(len(source["test"])):
        s,y=source["test"][i];d=digest(s);o=opening(s);od=digest(o)
        if d in excluded or od in seen_open or len(s.split())<9 or counts[y]>=64:continue
        excluded.add(d);seen_open.add(od);counts[y]+=1
        out.append(dict(role="test",sha256=d,y=y,opening=o,opening_hash=od))
        if min(counts)==64:break
    assert counts==[64,64]
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=load_rows(args.cache)
    with args.out.open("w") as f:
        wr=csv.DictWriter(f,fieldnames=["role","sha256","y","opening_hash"],extrasaction="ignore")
        wr.writeheader();wr.writerows(rows)
    print(len(rows),hashlib.sha256(args.out.read_bytes()).hexdigest())
if __name__=="__main__":main()
