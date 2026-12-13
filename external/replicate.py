"""Measure held-out prompt-order sensitivity with pinned Qwen2.5-1.5B-Instruct."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from splits import allocate, LABELS, prompt_ids, ROOT
from run import auc, corr, packs, padded, unit

DOSES = [0., -.01, .01, .1]


class CalibrationComplete(Exception):
    pass


def dump_rows(path, rows):
    temp = path.with_suffix(".part")
    with temp.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    temp.replace(path)


def dump_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def verify_allocation(rows, task):
    with (ROOT/"external"/"splits.csv").open() as f:
        expected = [(r["role"],r["sha256"],int(r["y"])) for r in csv.DictReader(f) if r["task"]==task]
    assert [(r["role"],r["sha256"],r["y"]) for r in rows] == expected


def calibrate(rows, ids, model, norm, batch_size):
    d = model.config.hidden_size
    h = np.empty((len(rows),d), dtype=np.float32)
    z = np.empty_like(h)
    ordered = sorted(range(len(rows)), key=lambda i:len(ids[i]))
    for batch in packs(ordered, batch_size):
        def capture(_, inputs, out):
            h[batch] = inputs[0][:,-1].float().numpy()
            z[batch] = out[:,-1].float().numpy()
            raise CalibrationComplete
        tok, mask, pos = padded([ids[i] for i in batch])
        hook = norm.register_forward_hook(capture)
        try:
            model.model(input_ids=tok, attention_mask=mask, position_ids=pos, use_cache=False)
        except CalibrationComplete:
            pass
        finally:
            hook.remove()
    probe = np.array([r["role"]=="probe" for r in rows])
    steer = ~probe
    y = np.array([r["y"] for r in rows])
    f = z[probe].astype(float)
    mean = f.mean(axis=0)
    f -= mean
    f /= np.sqrt(np.mean((f*f).sum(axis=1)))
    w = unit(f.T @ np.linalg.solve(f@f.T+.1*np.eye(len(f)),2*y[probe]-1))
    v = unit(h[steer & (y==1)].astype(float).mean(0)-h[steer & (y==0)].astype(float).mean(0))
    gamma = norm.weight.float().numpy().astype(float)
    c = unit(w*gamma)
    return w,v,c,gamma,mean


def measure(rows, ids, model, block, norm, head, params, batch_size):
    w,v,c,gamma,mean = params
    d = model.config.hidden_size
    eps = model.config.rms_norm_eps
    scale = np.sqrt(d)*np.linalg.norm(w*gamma)
    b = c@v
    vt = torch.tensor(v, dtype=torch.float32)
    measured = [None] * len(rows)
    for batch in packs(sorted(range(len(rows)), key=lambda i:len(ids[i])), batch_size):
        tok, mask, pos = padded([ids[i] for i in batch])
        capture = {}
        def get_input(_, ins, outs):
            capture["h"] = ins[0][:,-1].float().numpy().astype(float)
            capture["z"] = outs[:,-1].float().numpy().astype(float)
        grab = norm.register_forward_hook(get_input)
        try:
            out = model.model(input_ids=tok, attention_mask=mask, position_ids=pos, use_cache=True)
        finally:
            grab.remove()
        g0 = (out.last_hidden_state[:,-1] @ head).float().numpy()
        cache = out.past_key_values
        clean = (capture["z"]-mean)@w
        r = np.linalg.norm(capture["h"], axis=1)
        x = capture["h"]/r[:,None]
        a,u,delta = x@c,x@v,d*eps/r**2
        theory_slope = (b*(1+delta)-a*u)/(1+delta)**1.5
        rt = torch.tensor(r,dtype=torch.float32)
        local = np.empty((len(batch),len(DOSES)))
        gap = np.empty_like(local)
        for j,t in enumerate(DOSES):
            cache.crop(tok.shape[1]-1)
            def change(_, ins):
                return (ins[0]+t*rt[:,None,None]*vt,*ins[1:])
            def view(_, ins, outs):
                local[:,j] = (outs[:,-1].float().numpy().astype(float)@w)/scale
            edit,watch = block.register_forward_pre_hook(change),norm.register_forward_hook(view)
            try:
                after = model.model(input_ids=tok[:,-1:],attention_mask=mask,position_ids=pos[:,-1:],
                                    past_key_values=cache,use_cache=True)
            finally:
                edit.remove()
                watch.remove()
            gap[:,j] = (after.last_hidden_state[:,-1]@head).float().numpy()
        ts = np.asarray(DOSES)
        expected = (a[:,None]+b*ts)/np.sqrt(1+delta[:,None]+2*u[:,None]*ts+ts**2)
        for j,i in enumerate(batch):
            measured[i]=dict(sha256=rows[i]["sha256"], y=rows[i]["y"], clean_margin=float(g0[j]),
                           probe_score=float(clean[j]), b=float(b), local_pred_slope=float(theory_slope[j]),
                           local_fd_slope=float((local[j,2]-local[j,1])/.02),
                           terminal_fd_slope=float((gap[j,2]-gap[j,1])/.02),
                           gap_zero=float(gap[j,0]),gap_minus=float(gap[j,1]),gap_plus=float(gap[j,2]),
                           gap_tenth=float(gap[j,3]), abs_local_curve_error=float(abs(local[j]-expected[j]).max()))
    return measured


def metrics(rows):
    col=lambda k:np.array([r[k] for r in rows],dtype=float)
    y=col("y").astype(bool)
    true=col("terminal_fd_slope")
    pred=col("local_pred_slope")
    take=abs(true)>1.e-3
    neg=true[take]<0
    return dict(n=len(y),n_positive=int(sum(y)),n_negative=int(sum(~y)),n_resolved=int(sum(take)),
                output_negative=int(sum(neg)),predicted_negative=int(sum(pred<0)),
                angle_deg=float(np.degrees(np.arccos(np.clip(col("b")[0],-1,1)))),
                probe_auc=auc(col("probe_score"),y),clean_auc=auc(col("clean_margin"),y),
                clean_accuracy=float(np.mean((col("clean_margin")>0)==y)),
                terminal_negative_auc=auc(-pred[take],neg),spearman=corr(pred,true),
                local_sign_agreement=float(np.mean((pred<0)==(col("local_fd_slope")<0))),
                max_abs_cached_full=float(abs(col("gap_zero")-col("clean_margin")).max()),
                max_abs_local_error=float(col("abs_local_curve_error").max()),
                output_negative_tenth=int(sum(col("gap_tenth")<col("gap_zero"))))


def compare(records):
    raw=[np.array([[r[k] for k in ("y","clean_margin","terminal_fd_slope")] for r in rows])
         for rows in records]
    x,z=raw
    assert [r["sha256"] for r in records[0]]==[r["sha256"] for r in records[1]]
    def one(ix):
        a,b=x[ix],z[ix]
        good=(abs(a[:,2])>.001)&(abs(b[:,2])>.001)
        return [auc(b[:,1],b[:,0].astype(bool))-auc(a[:,1],a[:,0].astype(bool)),
                np.mean((b[:,1]>0)!=(a[:,1]>0)),
                np.mean((b[good,2]>0)!=(a[good,2]>0)) if good.any() else np.nan]
    rng=np.random.default_rng(9417)
    n=len(x)
    y=x[:,0].astype(bool)
    samples=[]
    for k in range(2000):
        ix=np.r_[rng.choice(np.flatnonzero(y),sum(y),replace=True),
                 rng.choice(np.flatnonzero(~y),sum(~y),replace=True)]
        samples.append(one(ix))
    estimate=one(np.arange(n))
    ci=np.nanpercentile(samples,[2.5,97.5],axis=0).T
    good=(abs(x[:,2])>.001)&(abs(z[:,2])>.001)
    return dict(paired_n=n,paired_resolved=int(sum(good)),terminal_sign_flips=int(sum((x[good,2]>0)!=(z[good,2]>0))),
                same_clean_choice=int(sum((x[:,1]>0)==(z[:,1]>0))),metrics={label:dict(estimate=float(e),ci=iv.tolist())
                for label,e,iv in zip(["clean_auc_swapped_minus_canonical","clean_choice_flip_rate","terminal_sign_flip_rate"],estimate,ci)})


@torch.inference_mode()
def analyze(args, tok, model, task):
    root=args.out/task
    root.mkdir(parents=True,exist_ok=True)
    rows=allocate(args.cache,tok,task)
    verify_allocation(rows,task)
    train=[r for r in rows if r["role"]!="test"]
    test=[r for r in rows if r["role"]=="test"]
    labels=[tok.encode(s,add_special_tokens=False).ids for s in LABELS[task]]
    assert all(len(l)==1 for l in labels)
    head=model.get_output_embeddings().weight
    head=head[labels[0][0]]-head[labels[1][0]]
    layer=model.config.num_hidden_layers//2
    block=model.model.layers[layer]
    norm=block.input_layernorm
    train_ids=[prompt_ids(tok,r["text"],task,False) for r in train]
    print(task,"fitting",flush=True)
    params=calibrate(train,train_ids,model,norm,args.batch)
    pairs=[]
    for reversed_order in (False,True):
        order="swapped" if reversed_order else "canonical"
        exist=root/f"{order}.csv"
        if exist.exists():
            with exist.open() as f:
                result=[{k:(v if k=="sha256" else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
        else:
            print(task,order,"measuring",flush=True)
            ids=[prompt_ids(tok,r["text"],task,reversed_order) for r in test]
            result=measure(test,ids,model,block,norm,head,params,args.batch)
            dump_rows(exist,result)
        assert [r["sha256"] for r in result]==[r["sha256"] for r in test]
        audit=metrics(result)
        assert audit["max_abs_cached_full"]<.01 and audit["max_abs_local_error"]<1.e-4, audit
        dump_json(root/f"{order}.json",audit)
        pairs.append(result)
    dump_json(root/"paired.json",compare(pairs))
    print(task,"finished",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",required=True,type=Path)
    ap.add_argument("--out",type=Path,default=Path(__file__).parent/"results")
    ap.add_argument("--threads",default=2,type=int)
    ap.add_argument("--batch",default=4,type=int)
    ap.add_argument("--task",choices=LABELS,action="append")
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=args.cache/"qwen15i"
    tok=Tokenizer.from_file(str(root/"tokenizer.json"))
    model=AutoModelForCausalLM.from_pretrained(root,torch_dtype=torch.float32,attn_implementation="sdpa").eval()
    args.out.mkdir(parents=True,exist_ok=True)
    dump_json(args.out/"runtime.json",dict(torch=torch.__version__,transformers=transformers.__version__,
             numpy=np.__version__,dtype=str(model.dtype),threads=args.threads,batch=args.batch,
             layer_zero_based=model.config.num_hidden_layers//2,doses=DOSES,seed=78411))
    for task in args.task or LABELS:
        if not (args.out/task/"paired.json").exists():
            analyze(args,tok,model,task)


if __name__=="__main__":
    main()

