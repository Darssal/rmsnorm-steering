"""Run the domain-held-out UCI preregistered pilot using the pinned upstream C model."""
import csv
import ctypes as ct
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from build_native import CACHE, HERE, build, fetch

LAYER = 3
D = 288
EPS = 1e-5
TS = np.array([-.001, 0., .001, .02, .2, 1., 4.])
SOURCES = {"probe": "amazon_cells", "direction": "yelp", "test": "imdb"}
FP = ct.POINTER(ct.c_float)
IP = ct.POINTER(ct.c_int)


def fptr(x):
    return x.ctypes.data_as(FP)


def iptr(x):
    return x.ctypes.data_as(IP)


class Model:
    def __init__(self):
        self.lib = ct.CDLL(str(CACHE / "hooks.so"))
        self.lib.initialize.argtypes = [ct.c_char_p, ct.c_char_p, IP, FP]
        self.lib.initialize.restype = ct.c_int
        self.lib.prefix.argtypes = [IP, ct.c_int]
        self.lib.prefix.restype = None
        self.lib.tokenize_prompt.argtypes = [ct.c_char_p, IP]
        self.lib.tokenize_prompt.restype = ct.c_int
        self.lib.last_token.argtypes = [ct.c_int, ct.c_int, FP, FP, FP, ct.c_float]
        self.lib.last_token.restype = ct.c_float
        self.lib.reference_gap.argtypes = [IP, ct.c_int]
        self.lib.reference_gap.restype = ct.c_float
        self.details = np.empty(4, np.int32)
        self.gamma = np.empty(D, np.float32)
        rc = self.lib.initialize(str(CACHE/"stories15M.bin").encode(), str(CACHE/"tokenizer.bin").encode(),
                                 iptr(self.details), fptr(self.gamma))
        assert rc == 0 and self.details[0] == D, (rc, self.details)

    def tokenize(self, text):
        raw = (text + " Overall, it was").encode()
        tokens = np.empty(len(raw)+5, np.int32)
        n = self.lib.tokenize_prompt(raw, iptr(tokens))
        assert n <= self.details[1], (text, n)
        return tokens[:n]

    def prefix(self, toks):
        self.lib.prefix(iptr(toks), len(toks)-1)

    def last(self, toks, v=None, alpha=0.):
        pre, post = (np.empty(D, np.float32) for _ in range(2))
        gap = self.lib.last_token(int(toks[-1]),len(toks)-1,fptr(pre),fptr(post),
                                  fptr(v) if v is not None else None, alpha)
        return pre, post, gap


def uid(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write_csv(name, rows):
    with (HERE/name).open("w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def load_domains():
    records = []
    with zipfile.ZipFile(CACHE/"uci331.zip") as z:
        for role, domain in SOURCES.items():
            txt = z.read("sentiment labelled sentences/"+domain+"_labelled.txt").decode()
            for line, s in enumerate(txt.split("\n"), start=1):
                if not s.strip():
                    continue
                text, y = s.strip().rsplit("\t", 1)
                text = text.strip()
                key = " ".join(text.casefold().split())
                records.append(dict(role=role, domain=domain, line=line, label=int(y), id=uid(key),
                                    sort=uid("rms-v1:"+key), text=text))
    counts = Counter(row["id"] for row in records)
    splits = {}
    for role in SOURCES:
        split = []
        for y in [0, 1]:
            valid = [r for r in records if r["role"] == role and r["label"] == y and counts[r["id"]] == 1]
            split.extend(sorted(valid, key=lambda r: r["sort"])[:128])
        assert len(split) == 256
        splits[role] = split
    selected = [r for rs in splits.values() for r in rs]
    assert len({r["id"] for r in selected}) == len(selected)
    write_csv("splits.csv", [{k:r[k] for k in ("role","domain","line","label","id")} for r in selected])
    write_csv("duplicates_excluded.csv", [{k:r[k] for k in ("role","domain","line","label","id")}
                                         for r in records if counts[r["id"]] > 1])
    return splits, len(records), sum(counts[r["id"]] > 1 for r in records)


def interval(n, total):
    z = 1.959963985
    p = n/total
    div = 1 + z*z/total
    mid = (p + z*z/(2*total))/div
    radius = z * np.sqrt(p*(1-p)/total + z*z/(4*total**2))/div
    return [max(0., mid-radius), min(1., mid+radius)]


def roc(y, score):
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, score))


def classify(A, B):
    if A == 0 or B == 0:
        return "boundary"
    if A < 0:
        return "decrease" if B < 0 else "dip"
    return "overshoot" if B < 0 else "increase"


def main():
    fetch()
    build()
    mdl = Model()
    data, source_n, duplicate_rows = load_domains()
    tensors = {}
    reference_errors = []
    for role, records in data.items():
        h, z, gaps, toks = [], [], [], []
        for r in records:
            tok = mdl.tokenize(r["text"])
            mdl.prefix(tok)
            raw, post, gap = mdl.last(tok)
            if len(gaps) == 0:
                reference = mdl.lib.reference_gap(iptr(tok), len(tok))
                reference_errors.append(abs(reference-gap))
            toks.append(tok)
            h.append(raw)
            z.append(post)
            gaps.append(gap)
        tensors[role] = (np.asarray(h), np.asarray(z), np.asarray(gaps),
                         np.array([r["label"] for r in records]), toks)
        print(role, "loaded", len(toks), flush=True)
    assert max(reference_errors) < 1e-5
    _, zfit, _, yfit, _ = tensors["probe"]
    hpool, _, _, ypool, _ = tensors["direction"]
    htest, ztest, gaps0, labels, tokens = tensors["test"]
    htest = htest.astype(float)
    fitter = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(zfit.astype(float), yfit)
    w = fitter.coef_[0]
    intercept = fitter.intercept_[0]
    effective = mdl.gamma.astype(float) * w
    cnorm = np.linalg.norm(effective)
    c = effective/cnorm
    scores0 = ztest.astype(float) @ w + intercept
    norms = np.linalg.norm(htest, axis=1)
    hhat = htest/norms[:,None]
    a = hhat@c
    delta = D*EPS/norms**2
    results = {
        "checkpoint": "karpathy/tinyllamas stories15M.bin", "width": D, "layer_zero_based": LAYER,
        "token_good": int(mdl.details[2]), "token_bad": int(mdl.details[3]),
        "records_total": source_n, "excluded_duplicate_rows": duplicate_rows,
        "domain_splits": {role: len(rows) for role, rows in data.items()},
        "context_max": int(max(len(t) for _,_,_,_,ts in tensors.values() for t in ts)),
        "zero_perturbation_reference_errors": reference_errors,
        "probe_accuracy_imdb": float(((scores0>0) == labels).mean()),
        "probe_auroc_imdb": roc(labels, scores0),
        "good_bad_accuracy_imdb": float(((gaps0>0) == labels).mean()),
        "good_bad_auroc_imdb": roc(labels, gaps0),
        "zero_gap_count": int((gaps0 == 0).sum()),
        "parameters": {"eps":EPS,"strengths":TS.tolist(),"probe_C":1,"bootstrap_seed":737,"draws":500},
        "runs": [],
    }
    prepared = []
    for k in [4,16,64]:
        for seed in [7,23,61]:
            rng = np.random.default_rng(seed)
            # Keep k sets nested within each class when the seed is fixed.
            groups = [rng.permutation(np.flatnonzero(ypool == y))[:k] for y in (0,1)]
            v = (hpool[groups[1]].mean(axis=0,dtype=float) - hpool[groups[0]].mean(axis=0,dtype=float))
            v = np.ascontiguousarray(v/np.linalg.norm(v), dtype=np.float32)
            b = c@v
            u = hhat@v
            A = b*(1+delta) - a*u
            B = b*u-a
            obs = np.empty((len(labels),len(TS),2))
            pred = intercept + np.sqrt(D)*cnorm*(a[:,None]+b*TS) / np.sqrt(
                1+delta[:,None]+2*u[:,None]*TS+TS**2)
            prepared.append((k, seed, v, b, u, A, B, obs, pred, groups))
    # Cache the deterministic unsteered prefix once per review. Changing the last
    # token recomputes its own K/V rows at every layer without touching earlier rows.
    for i, tok in enumerate(tokens):
        mdl.prefix(tok)
        for k, seed, v, b, u, A, B, obs, pred, groups in prepared:
            for j, t in enumerate(TS):
                if t == 0:
                    obs[i,j,:] = [scores0[i],gaps0[i]]
                    continue
                raw, post, gap = mdl.last(tok, v, norms[i]*t)
                assert np.max(np.abs(raw.astype(float)-htest[i])) < 1e-5
                obs[i,j,:] = [post.astype(float)@w+intercept, gap]
        if (i+1)%64 == 0:
            print("scans", i+1, flush=True)
    rows = []
    for k, seed, v, b, u, A, B, obs, pred, groups in prepared:
        slopes = (obs[:,2,1] - obs[:,0,1])/.002
        local = (obs[:,2,0] - obs[:,0,0])/.002
        theory = np.sqrt(D)*cnorm*A / (1+delta)**1.5
        nonzero = slopes != 0
        ty = slopes[nonzero] > 0
        rho = float(spearmanr(theory, slopes).statistic)
        phases = [classify(aa,bb) for aa,bb in zip(A,B)]
        auc = roc(ty, theory[nonzero])
        auc_base = roc(ty, -scores0[nonzero])
        rng = np.random.default_rng(737)
        auc_diffs = []
        if auc is not None:
            for _ in range(500):
                ii = rng.choice(len(ty),len(ty))
                rca = roc(ty[ii],theory[nonzero][ii])
                if rca is not None:
                    auc_diffs.append(rca - roc(ty[ii],-scores0[nonzero][ii]))
        stats = dict(k=k,seed=seed,b=float(b),theta_deg=float(np.rad2deg(np.arccos(b))),
                     acute_angle=bool(0<b<1), phase_counts=dict(Counter(phases)),
                     actual_terminal_neg=int((slopes<0).sum()), actual_terminal_zero=int((slopes==0).sum()),
                     negative_terminal_wilson95=interval(int((slopes<0).sum()),len(labels)),
                     predicted_local_neg=int((A<0).sum()),
                     negative_local_wilson95=interval(int((A<0).sum()),len(labels)),
                     local_opposite_sign_count=int(((local*theory)<0).sum()),
                     max_abs_local_score_error=float(np.abs(obs[:,:,0]-pred).max()),
                     spearman_local_slope_vs_terminal=rho,
                     terminal_sign_accuracy=float(((theory[nonzero]>0)==ty).mean()),
                     majority_always_positive_accuracy=float(ty.mean()),
                     auc_local_slope_predicts_terminal_positive=auc,
                     auc_minus_initial_probe_predicts_terminal_positive=auc_base,
                     auc_difference_95pct=[float(x) for x in np.quantile(auc_diffs,[.025,.975])] if auc_diffs else None,
                     direction_sample_ids_by_label=[[data["direction"][idx]["id"] for idx in g] for g in groups])
        results["runs"].append(stats)
        for i,r in enumerate(data["test"]):
            row = dict(k=k,seed=seed,id=r["id"],line=r["line"],label=int(labels[i]),h_norm=norms[i],
                       a=a[i],b=b,u=u[i],A=A[i],B=B[i],phase=phases[i],
                       turning_t=-A[i]/B[i] if A[i]*B[i]<0 else "",
                       analytic_probe_slope=theory[i], numeric_probe_slope=local[i], terminal_slope=slopes[i])
            for j,t in enumerate(TS):
                row[f"probe_at_{t:g}"] = obs[i,j,0]
                row[f"gap_at_{t:g}"] = obs[i,j,1]
            rows.append(row)
    write_csv("predictions.csv", rows)
    with (HERE/"results.json").open("w") as f:
        json.dump(results,f,indent=2,allow_nan=False)
    print("finished",len(rows),"test-example/direction pairs",flush=True)


if __name__ == "__main__":
    main()
