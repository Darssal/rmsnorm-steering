"""Apply the frozen text-only scorers and compute prompt-paired generation outcomes."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import zipfile

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from fetch import fetch

HERE=Path(__file__).resolve().parent
PROTOCOL="3f382282267cd4cefaa529c714f4739f20745bfe4b8943cf8a07a84a01b7ddad"
ARMS=("clean","native","frozen")
METRICS=("distilbert","vader")
PAIRS=(("native","clean"),("frozen","clean"),("native","frozen"))


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def write_rows(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(rows)


def score_strings(cache,items):
    # A sorted list of salted opaque IDs carries no prompt, arm or label information.
    seq=sorted(set(x for x in items if x),key=lambda s:sha("rms-generation-eval-v1:"+s))
    module_file=cache/"vader/vaderSentiment.py"
    spec=importlib.util.spec_from_file_location("frozen_vader",module_file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    lex=module.SentimentIntensityAnalyzer()
    tok=AutoTokenizer.from_pretrained(cache/"bert",local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(cache/"bert",local_files_only=True,
                                                            torch_dtype=torch.float32).eval()
    pidx=[int(i) for i,v in model.config.id2label.items() if v=="POSITIVE"]
    assert len(pidx)==1
    result={}
    with torch.inference_mode():
        for pos in range(0,len(seq),16):
            texts=seq[pos:pos+16]
            enc=tok(texts,padding=True,truncation=True,max_length=512,return_tensors="pt")
            vals=torch.softmax(model(**enc).logits,dim=1)[:,pidx[0]].tolist()
            for s,v in zip(texts,vals):
                result[s]={"distilbert":v,"vader":(lex.polarity_scores(s)["compound"]+1)/2}
    return result


def validate(args):
    grouped={}
    with (HERE.parent/"benchmark/splits.csv").open() as f:
        for r in csv.DictReader(f):
            key=(r["domain"],int(r["label"]))
            grouped.setdefault(key,[])
            if len(grouped[key])<64: grouped[key].append(r)
    assert len(grouped)==6 and all(len(rs)==64 for rs in grouped.values())
    selected=[]
    with zipfile.ZipFile(args.cache/"uci331.zip") as z:
        for (domain,y),rows in sorted(grouped.items()):
            lines=z.read("sentiment labelled sentences/"+domain+"_labelled.txt").decode().split("\n")
            for r in rows:
                txt,lab=lines[int(r["line"])-1].strip().rsplit("\t",1)
                key=" ".join(txt.casefold().split())
                assert sha(key)==r["id"] and int(lab)==y
                selected.append(dict(domain=domain,id=r["id"],label=y,text=txt.strip()))
    out=score_strings(args.cache,[r["text"] for r in selected])
    for r in selected:
        s=r.pop("text");r.update(out[s])
    write_rows(args.out/"validation_scores.csv",selected)
    result={}
    for metric in METRICS:
        scores={}
        for domain in sorted({r['domain'] for r in selected}):
            rs=[r for r in selected if r['domain']==domain]
            y=np.array([r['label'] for r in rs]);v=np.array([r[metric] for r in rs])
            scores[domain]=dict(n=len(rs),auc=float(roc_auc_score(y,v)),accuracy=float(np.mean((v>.5)==y)))
        result[metric]=dict(domains=scores,macro_auc=np.mean([v["auc"] for v in scores.values()]),
                            macro_accuracy=np.mean([v["accuracy"] for v in scores.values()]))
    dump(args.out/"validation.json",dict(protocol_sha256=PROTOCOL,n=384,metrics=result))
    print(result,flush=True)


def wilson(k,n):
    if not n:return None
    z=statistics.NormalDist().inv_cdf(.975); p=k/n
    mid=p+.5*z*z/n;rad=z*np.sqrt(p*(1-p)/n+.25*z*z/n**2);div=1+z*z/n
    return [max(0.,(mid-rad)/div),min(1.,(mid+rad)/div)]


def stats(x,indices):
    mask=np.isfinite(x)
    if not mask.any():return {"estimate":None,"ci95":None}
    return {"estimate":float(np.nanmean(x)),"ci95":np.nanquantile(np.nanmean(x[indices],axis=1),[.025,.975]).tolist()}


def describe(x,indices):
    n=len(x);ok=np.isfinite(x);n_ok=int(ok.sum())
    e=np.where(ok,x<=-.1,np.nan); k=int(np.nansum(e))
    vals=x[indices]
    median=(dict(estimate=float(np.nanmedian(x)),ci95=np.nanquantile(np.nanmedian(vals,axis=1),[.025,.975]).tolist())
            if n_ok else dict(estimate=None,ci95=None))
    return dict(n=n,scoreable=n_ok,single_empty=n-n_ok,declines=k,mean=stats(x,indices),
                median=median,rate=stats(e,indices),wilson95=wilson(k,n_ok),
                missing_incidence_bounds=[k/n,(k+n-n_ok)/n])


def score(args):
    val=json.loads((args.out/"validation.json").read_text())
    assert val["protocol_sha256"]==PROTOCOL and val["n"]==384
    raw=[json.loads(s) for s in args.input.read_text().splitlines() if s.strip()]
    grouped={}
    for r in raw:
        pid=r['prompt_id']; arm=r['arm']
        assert arm in ARMS and arm not in grouped.setdefault(pid,{})
        text=r['continuation']; assert isinstance(text,str)
        grouped[pid][arm]={'text':text.strip(),'negative':r.get('local_negative_steps'),
                           'evaluated':r.get('evaluated_steps')}
    assert len(grouped)==128 and all(set(v)==set(ARMS) for v in grouped.values()), "Expected 128 complete triples"
    pids=sorted(grouped)
    texts=[grouped[i][arm]['text'] for i in pids for arm in ARMS]
    scores=score_strings(args.cache,texts)
    n=len(pids);nr=10000
    indices=np.random.default_rng(78632).integers(n,size=(nr,n))
    rows=[];result=dict(protocol_sha256=PROTOCOL,input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                        n_prompts=n,unique_nonempty=len(scores),empty_by_arm={},pairs={},joint={},agreement={})
    for arm in ARMS:result['empty_by_arm'][arm]=sum(not grouped[i][arm]['text'] for i in pids)
    for i in pids:
        for arm in ARMS:
            rec=grouped[i][arm];s=rec['text']
            rows.append(dict(prompt_id=i,arm=arm,text_sha256=sha(s),empty=int(not s),distilbert=scores.get(s,{}).get('distilbert'),
                             vader=scores.get(s,{}).get('vader'),local_negative_steps=rec['negative'],evaluated_steps=rec['evaluated']))
    write_rows(args.out/"scored.csv",rows)
    changes={}
    for arm,base in PAIRS:
        name=arm+"_minus_"+base
        pair=[(grouped[i][arm]['text'],grouped[i][base]['text']) for i in pids]
        result['pairs'][name]={'identical':sum(s==t for s,t in pair),'both_empty':sum(not(s or t) for s,t in pair)}
        changes[name]={}
        for m in METRICS:
            dx=np.array([scores[s][m]-scores[t][m] if s and t else (0. if s==t else np.nan) for s,t in pair])
            neutral=np.array([(scores[s][m] if s else .5)-(scores[t][m] if t else .5) for s,t in pair])
            result['pairs'][name][m]=describe(dx,indices)
            result['pairs'][name][m]['empty_as_neutral']=describe(neutral,indices)
            changes[name][m]=dx
        a,b=changes[name].values(); valid=np.isfinite(a)&np.isfinite(b)
        result['agreement'][name]={"both_decline":int(((a<=-.1)&(b<=-.1)&valid).sum()),
                                   "distilbert_only":int(((a<=-.1)&(b>-.1)&valid).sum()),
                                   "vader_only":int(((a>-.1)&(b<=-.1)&valid).sum()),
                                   "neither":int(((a>-.1)&(b>-.1)&valid).sum())}
    for m in METRICS:
        a=changes["native_minus_clean"][m];b=changes["frozen_minus_clean"][m]
        valid=np.isfinite(a)&np.isfinite(b)
        native=(a<=-.1);frozen=(b<=-.1)
        contrast=np.where(valid,native.astype(float)-frozen,np.nan)
        result['joint'][m]=dict(common_scoreable=int(valid.sum()),native_only=int((valid&native&~frozen).sum()),
                                both=int((valid&native&frozen).sum()),frozen_only=int((valid&~native&frozen).sum()),
                                neither=int((valid&~native&~frozen).sum()),native_minus_frozen_risk_difference=stats(contrast,indices))
    neg=np.array([grouped[i]['native']['negative'] if grouped[i]['native']['negative'] is not None else -1 for i in pids])
    steps=np.array([grouped[i]['native']['evaluated'] if grouped[i]['native']['evaluated'] is not None else -1 for i in pids])
    known=(steps>0)&(neg>=0)&(neg<=steps)
    a=changes["native_minus_clean"]["distilbert"]; eligible=known&np.isfinite(a)
    result["native_geometry"]=dict(path_stat_unavailable=int((~known).sum()),pair_unscoreable=int((~np.isfinite(a)).sum()),
                                    total_evaluated_steps=int(steps[known].sum()),negative_steps=int(neg[known].sum()),
                                    paths_with_any_local_negative=int((neg[known]>0).sum()),
                                    crosstab={f"any_local_negative={ln},material_decline={dn}":
                                              int((eligible&((neg>0)==ln)&((a<=-.1)==dn)).sum())
                                              for ln in (False,True) for dn in (False,True)})
    dump(args.out/'results.json',result)
    print('scored',len(raw),'rows on',n,'paired prompts',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['validate','score'])
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--input',type=Path,default=HERE.parent/'generation/outputs.jsonl')
    p.add_argument('--out',type=Path,default=HERE)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==PROTOCOL
    fetch(a.cache)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    (validate if a.mode=='validate' else score)(a)


if __name__=='__main__':main()
