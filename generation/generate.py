"""Generate matched clean, native, and frozen continuations under the locked design."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from corpus import load_rows,prompt,ROOT
from replicate import calibrate
from run import auc,packs,padded

ARMS=["clean","native","frozen"]
MAX_STEPS=32
DOSE=.25

def save_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)

@torch.inference_mode()
def generate(batch,model,tok,block,params):
    w,v,c,gamma,mean=params
    d=len(v);eps=model.config.rms_norm_eps
    v32=torch.tensor(v,dtype=torch.float32)
    scale=np.sqrt(d)*np.linalg.norm(gamma*w)
    b=float(c@v)
    arms=np.tile(ARMS,len(batch))
    n=len(arms)
    dosage=torch.tensor(np.where(arms=="clean",0.,DOSE),dtype=torch.float32)[:,None]
    frozen=torch.tensor(arms=="frozen")
    ids=[prompt(tok,r["opening"]) for r in batch for arm in ARMS]
    tokens,mask,pos=padded(ids)
    eos={tok.token_to_id("<|im_end|>"),tok.token_to_id("<|endoftext|>")}
    assert None not in eos
    cache=None
    trajectories=[[] for _ in arms]
    new_ids=[[] for _ in arms]
    finished=np.zeros(n,dtype=bool)
    stop=["token_budget"]*n
    probe1=np.zeros(n,dtype=float)
    for step in range(MAX_STEPS):
        state={}
        def edit(module,inp):
            residual=inp[0]
            h=residual[:,-1].float()
            rad=torch.linalg.vector_norm(h,dim=-1,keepdim=True)
            denom=torch.rsqrt(h.square().mean(dim=-1,keepdim=True)+eps)
            state["pre"]=h.numpy()
            state["r"]=rad[:,0].numpy()
            state["denom"]=denom
            state["clean_z"]=(block.input_layernorm.weight*(h*denom).to(residual.dtype)).float().numpy()
            z=residual.clone()
            z[:,-1]=(h+dosage*rad*v32).to(dtype=residual.dtype)
            return (z,*inp[1:])
        def freeze(module,inp,out):
            z=out.clone()
            z[frozen,-1]=module.weight*(inp[0][frozen,-1].float()*state["denom"][frozen]).to(inp[0].dtype)
            state["post_z"]=z[:,-1].float().numpy()
            return z
        hooks=[block.register_forward_pre_hook(edit),block.input_layernorm.register_forward_hook(freeze)]
        try:
            out=model.model(input_ids=tokens,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True)
        finally:
            for hook in hooks:hook.remove()
        cache=out.past_key_values
        logits=model.get_output_embeddings()(out.last_hidden_state[:,-1,:])
        selected=logits.argmax(-1)
        r=state["r"].astype(float)
        x=state["pre"].astype(float)/r[:,None]
        a=x@c;u=x@v;q=d*eps/r**2
        slope=(b*(1+q)-a*u)/(1+q)**1.5
        t=dosage[:,0].numpy().astype(float)
        local0=(state["clean_z"]@w)/scale
        local=(state["post_z"]@w)/scale
        if step==0:probe1=(state["clean_z"]-mean)@w
        assert np.allclose(local[arms=="clean"],local0[arms=="clean"],atol=1.e-7)
        # An unrounded finite-dose normalizer prediction; use each arm's matching formula.
        predicted=(a+b*t)/np.sqrt(1+q+2*u*t+t*t)
        predicted[arms=="frozen"]=((a+b*t)/np.sqrt(1+q))[arms=="frozen"]
        for j,picked in enumerate(selected.tolist()):
            if finished[j]:continue
            trajectories[j].append(dict(step=step,selected_id=picked,a=float(a[j]),u=float(u[j]),q=float(q[j]),
                                        slope=float(slope[j]),local_pre=float(local0[j]),local_post=float(local[j]),
                                        analytic_post=float(predicted[j])))
            if picked in eos:
                finished[j]=True;stop[j]="eos"
            else:new_ids[j].append(picked)
        if finished.all() or step+1==MAX_STEPS:break
        tokens=selected[:,None]
        mask=torch.cat([mask,torch.ones((n,1),dtype=mask.dtype)],dim=1)
        pos=pos[:,-1:]+1
    result=[]
    for j,arm in enumerate(arms):
        r=batch[j//3]
        steps=trajectories[j]
        result.append(dict(prompt_id=r["sha256"],arm=arm,continuation=tok.decode(new_ids[j],skip_special_tokens=True),
                           generated_token_ids=new_ids[j],n_tokens=len(new_ids[j]),stop_reason=stop[j],
                           first_probe_score=float(probe1[j]),
                           local_negative_steps=sum(s["slope"]<0 for s in steps),
                           actual_finite_negative_steps=sum(s["local_post"]<s["local_pre"] for s in steps),
                           evaluated_steps=len(steps),steps=steps))
    return result

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--batch",type=int,default=8)
    args=ap.parse_args();outdir=Path(__file__).resolve().parent
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    allrows=load_rows(args.cache)
    expected= list(csv.DictReader((outdir/"splits.csv").open()))
    assert [(r["role"],r["sha256"],r["opening_hash"]) for r in expected]==[(r["role"],r["sha256"],r["opening_hash"]) for r in allrows]
    modelpath=args.cache/"qwen15i"
    tok=Tokenizer.from_file(str(modelpath/"tokenizer.json"))
    model=AutoModelForCausalLM.from_pretrained(modelpath,torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval()
    assert model.config.num_hidden_layers==28
    block=model.model.layers[14]
    train=[r for r in allrows if r["role"]!="test"]
    test=[r for r in allrows if r["role"]=="test"]
    params=calibrate(train,[prompt(tok,r["opening"]) for r in train],model,block.input_layernorm,args.batch)
    w,v,c,gamma,mean=params
    b=float(c@v)
    inputs=dict(model="Qwen/Qwen2.5-1.5B-Instruct",revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                dtype=str(model.dtype),torch=torch.__version__,transformers=transformers.__version__,layer=14,
                t=DOSE,thread_count=2,batch_prompts=args.batch,max_steps=MAX_STEPS,
                angle_deg=float(np.degrees(np.arccos(np.clip(b,-1,1)))),b=b,
                cohort_sha256=hashlib.sha256((outdir/"splits.csv").read_bytes()).hexdigest(),
                protocol_sha256=hashlib.sha256((outdir/"PROTOCOL.md").read_bytes()).hexdigest())
    save_json(outdir/"config.json",inputs)
    checkpoint=args.cache/"generation-review";checkpoint.mkdir(exist_ok=True)
    np.savez_compressed(checkpoint/"fit.npz",w=w,v=v,c=c,gamma=gamma,mean=mean)
    output=[]
    for ix,batch in enumerate(packs(test,args.batch)):
        path=checkpoint/f"batch_{ix:03}.json"
        if path.exists():
            data=json.loads(path.read_text())
            assert [r["prompt_id"] for r in data]==[r["sha256"] for r in batch for _ in ARMS]
        else:
            data=generate(batch,model,tok,block,params);save_json(path,data)
        output.extend(data)
        print(f"{ix+1} batches; {len(output)//3}/128 complete",flush=True)
    assert len({(r["prompt_id"],r["arm"]) for r in output})==384
    file=outdir/"outputs.jsonl";temp=file.with_suffix(".tmp")
    with temp.open("w") as f:
        for r in output:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    temp.replace(file)
    label={r["sha256"]:r["y"] for r in test}
    first=[r for r in output if r["arm"]=="clean"]
    desc=dict(n_prompt=len(test),n_outputs=len(output),clean_opening_probe_auc=auc(np.array([r["first_probe_score"] for r in first]),np.array([label[r["prompt_id"]]==1 for r in first])))
    for arm in ARMS:
        rows=[r for r in output if r["arm"]==arm]
        desc[arm]=dict(n=len(rows),neg_steps=sum(r["local_negative_steps"] for r in rows),
                       steps=sum(r["evaluated_steps"] for r in rows),negative_prompts=sum(r["local_negative_steps"]>0 for r in rows),
                       true_negative_steps=sum(r["actual_finite_negative_steps"] for r in rows),mean_new_tokens=float(np.mean([r["n_tokens"] for r in rows])),
                       capped=sum(r["stop_reason"]=="token_budget" for r in rows),empty=sum(not r["continuation"].strip() for r in rows),
                       local_max_error=max(abs(s["analytic_post"]-s["local_post"]) for r in rows for s in r["steps"]))
    save_json(outdir/"summary.json",desc)

if __name__=="__main__":main()
