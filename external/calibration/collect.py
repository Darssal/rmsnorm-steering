"""Select and measure independent canonical-order intervention-labelled calibrators."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
EXTERNAL = HERE.parent
sys.path.insert(0, str(EXTERNAL))
from splits import LABELS, allocate, digest, primary_select, prompt_ids, records
from replicate import calibrate, dump_rows, measure, verify_allocation


def new_rows(cache, tok, task, previous):
    train_path=cache/"data"/("sst_train.tsv" if task=="sst" else "news_train.csv")
    test_path=cache/"data"/("sst_test.tsv" if task=="sst" else "news_test.csv")
    train=records(train_path,task)
    exclude=[r["text"] for r in previous]+[r[2] for r in primary_select(cache,task)]
    exclude+= [s for s,y in records(test_path,task)]
    codes=lambda s:tuple(tok.encode(s,add_special_tokens=False).ids[:32])
    old_h={digest(s) for s in exclude}
    old_t={codes(s) for s in exclude}
    rng=np.random.default_rng(51703)
    rows=[]
    taken=[0,0]
    for i in rng.permutation(len(train)):
        s,y=train[i]
        if taken[y]>=32:
            continue
        h,t=digest(s),codes(s)
        if h in old_h or t in old_t:
            continue
        taken[y]+=1
        old_h.add(h)
        old_t.add(t)
        rows.append(dict(task=task,role="outcome_calibration",sha256=h,y=y,text=s))
        if min(taken)==32:
            break
    assert taken==[32,32]
    return rows


@torch.inference_mode()
def collect(cache,out,threads,batch):
    tok=Tokenizer.from_file(str(cache/"qwen15i"/"tokenizer.json"))
    frozen={}
    prior={}
    for task in LABELS:
        prior[task]=allocate(cache,tok,task)
        verify_allocation(prior[task],task)
        frozen[task]=new_rows(cache,tok,task,prior[task])
    manifest=[{k:v for k,v in r.items() if k!="text"} for task in LABELS for r in frozen[task]]
    manifest_path=out/"splits.csv"
    if manifest_path.exists():
        with manifest_path.open() as f:
            saved=list(csv.DictReader(f))
        assert all({k:str(v) for k,v in r.items()}==s for s,r in zip(saved,manifest)) and len(saved)==len(manifest)
    else:
        dump_rows(manifest_path,manifest)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model=AutoModelForCausalLM.from_pretrained(cache/"qwen15i",torch_dtype=torch.float32,attn_implementation="sdpa").eval()
    block=model.model.layers[model.config.num_hidden_layers//2]
    norm=block.input_layernorm
    for task in LABELS:
        path=out/(task+"_outcomes.csv")
        if path.exists():
            continue
        existing=[r for r in prior[task] if r["role"]!="test"]
        print(task,"reconstructing frozen probe and direction",flush=True)
        ids=[prompt_ids(tok,r["text"],task,False) for r in existing]
        params=calibrate(existing,ids,model,norm,batch)
        w,v,c,gamma,mean=params
        # b depends only on the frozen training cohorts and model.
        reference=float(json.loads((EXTERNAL/"results"/task/"canonical.json").read_text())["angle_deg"])
        assert abs(np.degrees(np.arccos(c@v))-reference)<1.e-5
        plain=frozen[task]
        ids=[prompt_ids(tok,r["text"],task,False) for r in plain]
        targets=[tok.encode(s,add_special_tokens=False).ids for s in LABELS[task]]
        assert all(len(t)==1 for t in targets)
        head=model.get_output_embeddings().weight
        head=head[targets[0][0]]-head[targets[1][0]]
        print(task,"measuring 64 independent outcome labels",flush=True)
        measured=measure(plain,ids,model,block,norm,head,params,batch)
        assert max(r["abs_local_curve_error"] for r in measured)<1.e-4
        assert max(abs(r["gap_zero"]-r["clean_margin"]) for r in measured)<.01
        dump_rows(path,measured)
        print(task,"saved calibration labels",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=HERE)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--batch",type=int,default=8)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    collect(a.cache,a.out,a.threads,a.batch)
