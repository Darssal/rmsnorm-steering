"""Single mid-block intervention in pinned SmolLM2 or Qwen 2.5 base models."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
import torch
from transformers import AutoModelForCausalLM

SEED = 42183
TASKS = {
    "sst": ("Review: ", "\nSentiment (positive or negative):", " positive", " negative"),
    "news": ("Headline: ", "\nTopic (sports or business):", " sports", " business"),
}
STRENGTHS = np.array([0., -.001, .001, .05, .25, .75, 1.5, 3.])
SIZES = {"probe": 64, "steer": 64, "test": 64}  # per class

def select(cache, task):
    # Test IDs and deduplication are independent of activation values.
    corpus = {}
    for split in ["train","test"]:
        path = cache / "data" / (f"sst_{split}.tsv" if task == "sst" else f"news_{split}.csv")
        with path.open() as f:
            if task == "sst":
                source = [(r[0], int(r[1])) for r in csv.reader(f, delimiter="\t") if r]
            else:
                source = [(r[1], int(r[0] == "2")) for r in csv.reader(f) if r[0] in ("2","3")]
        corpus[split] = [(hashlib.sha256(" ".join(s.lower().split()).encode()).hexdigest(), s, y)
                         for s, y in source]
    testids = {d for d, _, _ in corpus["test"]}
    used = set()
    rng = np.random.default_rng(SEED)
    rows = []
    for role, n in SIZES.items():
        split = "test" if role == "test" else "train"
        selected = {0: 0, 1: 0}
        for i in rng.permutation(len(corpus[split])):
            digest, text, y = corpus[split][i]
            if digest in used or (role != "test" and digest in testids) or selected[y] >= n:
                continue
            used.add(digest)
            rows.append((role,digest,text,y))
            selected[y] += 1
            if min(selected.values()) == n:
                break
        assert min(selected.values()) == n
    return rows

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def packs(items, size):
    for start in range(0, len(items), size):
        yield items[start:start+size]

def padded(ids):
    width = max(map(len, ids))
    mask = torch.tensor([[0] * (width-len(row)) + [1] * len(row) for row in ids], dtype=torch.long)
    tokens = torch.tensor([[0] * (width-len(row)) + row for row in ids], dtype=torch.long)
    positions = (mask.cumsum(1)-1).clamp_min(0)
    return tokens, mask, positions

def ranks(x):
    _, ix, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - .5 * (counts-1))[ix]

def auc(x, y):
    n1 = np.sum(y)
    n0 = len(y)-n1
    if not n0 or not n1:
        return None
    return float((ranks(x)[y].sum() - n1*(n1+1)/2)/(n0*n1))

def corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(ranks(x),ranks(y))[0,1])

@torch.inference_mode()
def analyze(args, tokenizer, model, task):
    start = time.monotonic()
    rows = select(args.cache, task)
    role, digest, text, label = map(np.array, zip(*rows))
    pre, suf, pos, neg = TASKS[task]
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    assert len(encode(pos)) == len(encode(neg)) == 1
    lm = model.get_output_embeddings().weight
    logit_dir = lm[encode(pos)[0]] - lm[encode(neg)[0]]
    ids = [encode(pre+s)[:40] + encode(suf) for s in text]
    # Sorting for compute efficiency, always write data in source-row order.
    ordered = sorted(range(len(rows)), key=lambda i:len(ids[i]))
    d = model.config.hidden_size
    layer = model.config.num_hidden_layers//2
    block = model.model.layers[layer]
    norm = block.input_layernorm
    gamma = norm.weight.cpu().numpy().astype(float)
    eps = model.config.rms_norm_eps
    h = np.empty((len(rows), d), dtype=np.float32)
    z = np.empty_like(h)
    g0 = np.empty(len(rows), dtype=np.float32)
    for batch in packs(ordered, args.batch):
        tok, mask, pids = padded([ids[i] for i in batch])
        def capture(_, inputs, outputs):
            h[batch] = inputs[0][:,-1].cpu().numpy()
            z[batch] = outputs[:,-1].cpu().numpy()
        hook = norm.register_forward_hook(capture)
        out = model.model(input_ids=tok, attention_mask=mask, position_ids=pids, use_cache=False)
        hook.remove()
        g0[batch] = (out.last_hidden_state[:,-1] @ logit_dir).cpu().numpy()
    probe, steer, test = [np.flatnonzero(role==name) for name in ["probe","steer","test"]]
    # Fixed ridge coefficient on mean-centered features with RMS row norm ~1.
    Z = z[probe].astype(float)
    Zmean = Z.mean(axis=0)
    Z -= Zmean
    scale = np.sqrt(np.mean((Z*Z).sum(axis=1)))
    Z /= scale
    Y = 2.*label[probe]-1.
    w = unit(Z.T @ np.linalg.solve(Z@Z.T+.1*np.eye(len(Z)), Y))
    c = unit(gamma*w)
    # Default held-out direction is the contrast of 16 raw residuals per class.
    def steer_vec(k):
        plus = steer[label[steer]==1][:k]
        minus = steer[label[steer]==0][:k]
        return unit(h[plus].astype(float).mean(0)-h[minus].astype(float).mean(0))
    vs = np.stack([steer_vec(k) for k in [4,16,64]])
    v = vs[1]
    b = c@v
    htest = h[test].astype(float)
    r = np.linalg.norm(htest,axis=1)
    x = htest/r[:,None]
    a, u = x@c, x@v
    delta = d*eps/r**2
    intercept, slope = b*(1+delta)-a*u, b*u-a
    pred_slope = intercept/(1+delta)**1.5
    actual = np.zeros((len(test),len(STRENGTHS)))
    gap = np.zeros_like(actual)
    vt = torch.tensor(v,dtype=torch.float32)
    for batch in packs(sorted(range(len(test)), key=lambda i:len(ids[test[i]])), args.batch):
        tok, mask, pids = padded([ids[test[i]] for i in batch])
        # Cache only earlier prompt positions. Reuse them unchanged for causal last-token edits.
        cache = model.model(input_ids=tok[:,:-1],attention_mask=mask[:,:-1],
                            position_ids=pids[:,:-1], use_cache=True).past_key_values
        rb = torch.tensor(r[batch],dtype=torch.float32)
        for j,t in enumerate(STRENGTHS):
            def modify(module, inputs):
                return (inputs[0]+float(t)*rb[:,None,None]*vt[None,None,:],*inputs[1:])
            def measure(module, inputs, out):
                actual[batch,j] = (out[:,-1].cpu().numpy().astype(float) @ w)/(np.sqrt(d)*np.linalg.norm(gamma*w))
            edit = block.register_forward_pre_hook(modify)
            watch = norm.register_forward_hook(measure)
            out = model.model(input_ids=tok[:,-1:],attention_mask=mask, position_ids=pids[:,-1:],
                              past_key_values=cache,use_cache=True)
            edit.remove()
            watch.remove()
            gap[batch,j] = (out.last_hidden_state[:,-1] @ logit_dir).cpu().numpy()
            cache.crop(tok.shape[1]-1)
    ip, im = 2,1
    actual_slope = (actual[:,ip]-actual[:,im])/.002
    terminal_slope = (gap[:,ip]-gap[:,im])/.002
    theory = (a[:,None]+b*STRENGTHS)/np.sqrt(1+delta[:,None]+2*u[:,None]*STRENGTHS+STRENGTHS**2)
    phases = np.where(intercept<0,np.where(slope<0,"decrease","dip"),np.where(slope<0,"peak","increase"))
    cache_out = args.cache/"measured"/args.model/task
    cache_out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache_out/"vectors.npz",h=h,z=z,w=w,c=c,v=v,vs=vs,gamma=gamma,label=label,
                        role=role,id=digest,baseline_gap=g0,t=STRENGTHS,test=test,gap=gap,local=actual,
                        norm_epsilon=eps,layer=layer)
    target = args.output/args.model/task
    target.mkdir(parents=True,exist_ok=True)
    with (target/"rows.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["text_sha256","label","t","a","u","b","r","q","phase","local","local_prediction","logit_gap"])
        for i,idx in enumerate(test):
            for j,t in enumerate(STRENGTHS):
                wr.writerow([digest[idx],label[idx],t,a[i],u[i],b,r[i],delta[i],phases[i],actual[i,j],theory[i,j],gap[i,j]])
    eps_gap = 1e-3
    resolved = abs(terminal_slope)>eps_gap
    testlabel=label[test].astype(bool)
    neglabel=terminal_slope[resolved]<0
    description = dict(model=args.model,task=task,seed=SEED,layer_zero_index=layer,per_class=SIZES,
                       eps=eps,probe_auc=auc((z[test]-Zmean)@w,testlabel),
                       unedited_logit_auc=auc(g0[test],testlabel),
                       unedited_logit_accuracy=float(np.mean((g0[test]>0)==testlabel)),
                       angle_deg=list(np.degrees(np.arccos(np.clip(vs@c,-1,1)))),
                       phase_counts={key:int(sum(phases==key)) for key in ["decrease","dip","peak","increase"]},
                       local_max_abs_error=float(np.abs(theory-actual).max()),
                       local_initial_sign_agreement=float(np.mean((actual_slope>0)==(pred_slope>0))),
                       max_baseline_cache_diff=float(abs(gap[:,0]-g0[test]).max()),
                       output_negative=int(sum(neglabel)),output_resolved=int(sum(resolved)),
                       output_slope_median=float(np.median(terminal_slope)),
                       output_spearman=corr(pred_slope,terminal_slope),output_negative_auroc=auc(-pred_slope[resolved],neglabel),
                       output_sign_accuracy=float(np.mean((pred_slope[resolved]<0)==neglabel)),
                       always_gain_sign_accuracy=float(np.mean(~neglabel)),
                       baseline_a_negative_auroc=auc(a[resolved],neglabel),baseline_u_negative_auroc=auc(u[resolved],neglabel),
                       baseline_gap_negative_auroc=auc(g0[test][resolved],neglabel),
                       runtime_seconds=round(time.monotonic()-start,2))
    assert description['local_max_abs_error'] < 2e-5
    assert description['max_baseline_cache_diff'] < .005
    (target/"summary.json").write_text(json.dumps(description,indent=2)+"\n")
    print(json.dumps(description),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",choices=["smol","qwen"],required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path("results"))
    ap.add_argument("--task",choices=list(TASKS),action="append")
    ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=args.cache/args.model
    tokenizer=Tokenizer.from_file(str(root/"tokenizer.json"))
    model=AutoModelForCausalLM.from_pretrained(root,torch_dtype=torch.float32,attn_implementation="sdpa").eval()
    for task in args.task or TASKS:
        analyze(args,tokenizer,model,task)
if __name__=="__main__":
    main()
