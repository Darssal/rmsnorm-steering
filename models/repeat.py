"""Endpoint input gradients and direction-draw sensitivity on the original test rows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from run import select, TASKS, unit, packs, padded, corr, auc

def measure(args, model, tokenizer, task):
    cache_dir=args.cache/"measured"/args.model/task
    data=np.load(cache_dir/"vectors.npz",allow_pickle=False)
    test=data["test"]
    rows=select(args.cache,task)
    assert np.array_equal(data["id"],[row[1] for row in rows])
    pre,suffix,pos,neg=TASKS[task]
    encode=lambda s: tokenizer.encode(s,add_special_tokens=False).ids
    ids=[encode(pre+rows[i][2])[:40]+encode(suffix) for i in test]
    lm=model.get_output_embeddings().weight
    logit_dir=lm[encode(pos)[0]]-lm[encode(neg)[0]]
    block=model.model.layers[int(data["layer"])]
    h=data["h"][test].astype(float)
    r=np.linalg.norm(h,axis=1)
    x=h/r[:,None]
    grad=np.empty_like(h)
    for batch in packs(sorted(range(len(test)),key=lambda i:len(ids[i])),args.batch):
        tok,mask,pids=padded([ids[i] for i in batch])
        with torch.no_grad():
            cache=model.model(input_ids=tok[:,:-1],attention_mask=mask[:,:-1],
                              position_ids=pids[:,:-1],use_cache=True).past_key_values
        change=torch.zeros((len(batch),1,model.config.hidden_size),requires_grad=True)
        edit=block.register_forward_pre_hook(lambda _,inputs:(inputs[0]+change,*inputs[1:]))
        out=model.model(input_ids=tok[:,-1:],attention_mask=mask,position_ids=pids[:,-1:],
                        past_key_values=cache,use_cache=True)
        edit.remove()
        gap=out.last_hidden_state[:,-1]@logit_dir
        grad[batch]=torch.autograd.grad(gap.sum(),change)[0][:,0].numpy()
    np.save(cache_dir/"output_gradient.npy",grad.astype(np.float32))
    observed=(data["gap"][:,2]-data["gap"][:,1])/.002
    primary=r*(grad@data["v"])
    validation=dict(max_error=float(np.max(abs(primary-observed))),
                    median_error=float(np.median(abs(primary-observed))),spearman=corr(primary,observed))
    assert validation["spearman"]>.99
    d=h.shape[1]
    q=d*data["norm_epsilon"]/r**2
    c=data["c"]
    a=x@c
    positive=np.flatnonzero((data["role"]=="steer") & (data["label"]==1))
    negative=np.flatnonzero((data["role"]=="steer") & (data["label"]==0))
    rng=np.random.default_rng(55019)
    target=args.output/args.model/task
    draws=[]
    for rep in range(20):
        plus,minus=rng.permutation(positive),rng.permutation(negative)
        for k in [4,16,64]:
            if rep and k==64:
                continue
            v=unit(data["h"][plus[:k]].astype(float).mean(0)-data["h"][minus[:k]].astype(float).mean(0))
            b=c@v
            pred=(b*(1+q)-a*(x@v))/(1+q)**1.5
            actual=r*(grad@v)
            resolved=abs(actual)>.001
            y=actual[resolved]<0
            draws.append(dict(draw=rep,k=k,theta=np.degrees(np.arccos(np.clip(b,-1,1))),
                              angle_acute=bool(b>0),local_negative=int(sum(pred<0)),n=len(test),
                              terminal_negative=int(sum(y)),resolved=int(sum(resolved)),
                              rho=corr(pred,actual),auc=auc(-pred[resolved],y),
                              sign_acc=float(np.mean((pred[resolved]<0)==y))))
    with (target/"draws.csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=list(draws[0]));wr.writeheader();wr.writerows(draws)
    (target/"gradient_check.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(args.model,task,validation,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["smol","qwen"],required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--task",choices=list(TASKS),action="append")
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=args.cache/args.model
    tokenizer=Tokenizer.from_file(str(root/"tokenizer.json"))
    model=AutoModelForCausalLM.from_pretrained(root,torch_dtype=torch.float32,attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    for task in args.task or TASKS: measure(args,model,tokenizer,task)

if __name__=="__main__": main()
