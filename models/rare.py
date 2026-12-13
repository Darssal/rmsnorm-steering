"""Measure all acute-angle initial declines discovered in the direction-draw screen."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from run import TASKS,select,unit

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path("results"))
    args=ap.parse_args()
    torch.set_num_threads(2)
    for root in sorted((args.cache/"measured").glob("*/*/vectors.npz")):
        model_name,task=root.parts[-3:-1]
        f=np.load(root)
        test=f["test"]
        h=f["h"][test].astype(float)
        r=np.linalg.norm(h,axis=1);x=h/r[:,None]
        a=x@f["c"];q=h.shape[1]*f["norm_epsilon"]/r**2
        pos=np.flatnonzero((f["role"]=="steer")&(f["label"]==1))
        neg=np.flatnonzero((f["role"]=="steer")&(f["label"]==0))
        rng=np.random.default_rng(55019)
        events=[]
        model=None
        for draw in range(20):
            plus,minus=rng.permutation(pos),rng.permutation(neg)
            for k in [4,16,64]:
                if draw and k==64:continue
                v=unit(f["h"][plus[:k]].astype(float).mean(0)-f["h"][minus[:k]].astype(float).mean(0))
                u=x@v;b=f["c"]@v
                A=b*(1+q)-a*u;B=b*u-a
                for i in np.flatnonzero((b>0)&(A<0)):
                    idx=test[i]
                    if model is None:
                        path=args.cache/model_name
                        model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float32,attn_implementation="sdpa").eval()
                        tokenizer=Tokenizer.from_file(str(path/"tokenizer.json"))
                        encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
                        rows=select(args.cache,task)
                        pre,suffix,pos_word,neg_word=TASKS[task]
                        lm=model.get_output_embeddings().weight
                        readout=lm[encode(pos_word)[0]]-lm[encode(neg_word)[0]]
                    assert rows[idx][1]==f["id"][idx]
                    token_ids=torch.tensor([encode(pre+rows[idx][2])[:40]+encode(suffix)])
                    block=model.model.layers[int(f["layer"])]
                    phase="dip" if B[i]>0 else "decrease"
                    turn=-A[i]/B[i] if B[i]>0 else None
                    strengths=[0,.001,.05,.25,1.,3.]
                    if turn is not None:strengths += [.5*turn,turn,2*turn]
                    points=[]
                    for t in sorted(set(strengths)):
                        def edit(module,inputs):
                            z=inputs[0].clone()
                            z[:,-1]+=torch.tensor(t*r[i]*v,dtype=z.dtype)
                            return (z,*inputs[1:])
                        def measure(module,inputs,out):
                            raw=out[0,-1].cpu().numpy().astype(float)@f["w"]
                            points.append(dict(t=t,local=raw/(np.sqrt(h.shape[1])*np.linalg.norm(f["gamma"]*f["w"]))))
                        hook=block.register_forward_pre_hook(edit)
                        watch=block.input_layernorm.register_forward_hook(measure)
                        out=model.model(input_ids=token_ids,use_cache=False)
                        hook.remove();watch.remove()
                        points[-1]["gap"]=float(out.last_hidden_state[0,-1]@readout)
                        points[-1]["theory"]=(a[i]+b*t)/np.sqrt(1+q[i]+2*u[i]*t+t*t)
                    err=max(abs(p["local"]-p["theory"]) for p in points)
                    assert err<2e-5
                    events.append(dict(draw=draw,k=k,text_sha256=f["id"][idx],phase=phase,angle_deg=np.degrees(np.arccos(b)),
                                       slope=A[i]/(1+q[i])**1.5,turn=turn,max_error=err,points=points))
        (args.output/model_name/task/"rare_events.json").write_text(json.dumps(events,indent=2)+"\n")

if __name__=="__main__":main()
