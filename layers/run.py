"""Audit natural cone occupancy at four preselected RMSNorm hooks per model."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from tokenizers import Tokenizer
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
from run import TASKS, SEED, auc, packs, padded, select, unit

PHASES = ["decrease", "dip", "peak", "increase"]


def collect(model, tokenizer, rows, task, layers, batch_size):
    prefix, suffix, _, _ = TASKS[task]
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False).ids
    ids = [tokenizer.encode(prefix+row[2], add_special_tokens=False).ids[:40] + suffix_ids for row in rows]
    order = sorted(range(len(ids)), key=lambda i:len(ids[i]))
    h = np.empty((len(layers), len(ids), model.config.hidden_size), np.float32)
    z = np.empty_like(h)
    batch = []

    def capture(layer_pos):
        def save(module, inputs, output):
            h[layer_pos, batch] = inputs[0][:,-1].cpu().numpy()
            z[layer_pos, batch] = output[:,-1].cpu().numpy()
        return save

    hooks = [model.model.layers[l].input_layernorm.register_forward_hook(capture(i)) for i,l in enumerate(layers)]
    try:
        with torch.inference_mode():
            for batch in packs(order, batch_size):
                tokens, mask, positions = padded([ids[i] for i in batch])
                model.model(input_ids=tokens,attention_mask=mask,position_ids=positions,use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return h, z


def fit_and_count(h, z, gamma, eps, rows, meta):
    role, digest, _, label = map(np.array, zip(*rows))
    p, s, test = [np.flatnonzero(role==name) for name in ("probe","steer","test")]
    features = z[p].astype(float)
    mean = features.mean(0)
    features -= mean
    features /= np.sqrt(np.mean((features**2).sum(1)))
    target = 2.0*label[p]-1.0
    w = unit(features.T @ np.linalg.solve(features@features.T + .1*np.eye(len(p)), target))
    c = unit(gamma*w)
    probe_auc = auc((z[test]-mean)@w,label[test].astype(bool))
    hh = h[test].astype(float)
    radii = np.linalg.norm(hh,axis=1)
    x = hh/radii[:,None]
    d = h.shape[-1]
    eta = d*eps/radii**2
    a = x@c
    summary, detail = [], []
    for k in [4,16,64]:
        plus, minus = s[label[s]==1][:k], s[label[s]==0][:k]
        v = unit(h[plus].astype(float).mean(0)-h[minus].astype(float).mean(0))
        b = float(v@c)
        if not -1.0 < b < 1.0:
            raise ValueError("Collinear readout and direction require a separate one-dimensional audit")
        u = x@v
        A, B = b*(1+eta)-a*u, b*u-a
        energy = u**2 +(a-b*u)**2/(1-b*b)
        cutoff = 2*b*(1+eta)/(1+b)
        passing = energy > cutoff
        phase = np.where(A<0,np.where(B<0,"decrease","dip"),np.where(B<0,"peak","increase"))
        assert not np.any((A < 0) & ~passing)
        assert np.max(energy) < 1+1e-8 and np.min(energy) >= 0
        if np.any((A==0)|(B==0)):
            raise ValueError("Boundary observation requires an explicit boundary label")
        common = {**meta,"k_per_class":k}
        summary.append({
            **common, "n_test":len(test),"probe_auc":probe_auc,
            "b":b,"theta_deg":float(np.degrees(np.arccos(b))),
            "plane_pass":int(passing.sum()),"energy_max":float(energy.max()),
            "threshold_min":float(cutoff.min()),"min_initial_numerator":float(A.min()),
            **{name:int(np.sum(phase==name)) for name in PHASES},
        })
        for j, i in enumerate(test):
            detail.append({**common, "id":digest[i],"label":int(label[i]),
                           "a":a[j],"u":u[j],"eta":eta[j],"plane_energy":energy[j],
                           "plane_threshold":cutoff[j],"A":A[j],"B":B[j],"phase":phase[j]})
    return summary, detail


def write_rows(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--model",choices=["smol","qwen"],required=True)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--batch",type=int,default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    target = Path(__file__).resolve().parent
    model_root = args.cache/args.model
    tokenizer = Tokenizer.from_file(str(model_root/"tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(model_root,torch_dtype=torch.float32,
                                                    attn_implementation="sdpa").eval()
    n = model.config.num_hidden_layers
    layers = [n//4,n//2,3*n//4,n-1]
    gamma = [model.model.layers[l].input_layernorm.weight.detach().numpy().astype(float) for l in layers]
    output_rows, detail_rows, mid_checks = [], [], []
    for task in TASKS:
        rows = select(args.cache,task)
        cache = args.cache/"layer_sweep"/args.model
        cache.mkdir(parents=True,exist_ok=True)
        cachefile = cache/(task+".npz")
        ids = np.array([row[1] for row in rows])
        if cachefile.exists():
            with np.load(cachefile) as stored:
                assert np.array_equal(stored["ids"], ids) and np.array_equal(stored["layers"],layers)
                h, z = stored["h"], stored["z"]
        else:
            h, z = collect(model,tokenizer,rows,task,layers,args.batch)
            with NamedTemporaryFile(dir=cache,suffix=".npz",delete=False) as tmp:
                temppath = Path(tmp.name)
                try:
                    np.savez(tmp,ids=ids,layers=layers,h=h,z=z)
                    tmp.flush()
                    temppath.replace(cachefile)
                finally:
                    temppath.unlink(missing_ok=True)
        for index, layer in enumerate(layers):
            meta = dict(model=args.model,task=task,layer=layer,depth=n,seed=SEED)
            sr, dr = fit_and_count(h[index],z[index],gamma[index],model.config.rms_norm_eps,rows,meta)
            output_rows.extend(sr)
            detail_rows.extend(dr)
            midfile = args.cache/"measured"/args.model/task/"vectors.npz"
            if layer==n//2 and midfile.exists():
                with np.load(midfile) as orig:
                    assert np.array_equal(ids,orig["id"])
                    errs = [float(np.max(np.abs(arr - orig[key]))) for arr,key in ((h[index],"h"),(z[index],"z"))]
                sm = ROOT/"models"/"results"/args.model/task/"summary.json"
                check = {"task":task,"layer":layer,"max_h_delta":errs[0],"max_z_delta":errs[1]}
                if sm.exists():
                    old = json.loads(sm.read_text())
                    check["auc_delta"] = sr[1]["probe_auc"]-old["probe_auc"]
                    check["phase_counts_match"] = old["phase_counts"]=={name:sr[1][name] for name in PHASES}
                    assert abs(check["auc_delta"]) < .001 and check["phase_counts_match"]
                assert max(errs) < 1e-3, errs
                mid_checks.append(check)
        print(args.model,task,"finished",flush=True)
    write_rows(target/(args.model+"_summary.csv"), output_rows)
    write_rows(target/(args.model+"_rows.csv"),detail_rows)
    (target/(args.model+"_checks.json")).write_text(json.dumps(mid_checks,indent=2)+"\n")


if __name__=="__main__":
    main()
