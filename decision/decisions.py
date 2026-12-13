"""Tabulate paired two-candidate winner changes. Uses the standard library."""
import csv
from collections import defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = [("smol", "sst"), ("smol", "news"), ("qwen", "sst"), ("qwen", "news")]
DOSES = [-.001, 0, .001, .05, .25, .75, 1.5, 3]


@lru_cache(maxsize=None)
def exact_interval(k, n):
    # Four category-by-label probabilities per dose. Familywise error <= .05.
    tail = .05 / 8.
    def lower(successes):
        if not successes:
            return 0.
        low, high = 0., 1.
        for _ in range(54):
            p = (low+high)/2
            upper_tail = sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(successes,n+1))
            if upper_tail < tail:
                low = p
            else:
                high = p
        return (low+high)/2
    return lower(k), 1.-lower(n-k)


def paired_bounds(losses, gains, sizes):
    """Propagate simultaneous exact marginal bounds through the stratified paired difference."""
    n = sum(sizes)
    lo = hi = 0.
    for loss, gain, size in zip(losses, gains, sizes):
        ll, lu = exact_interval(loss,size)
        gl, gu = exact_interval(gain,size)
        lo += (gl-lu)*size/n
        hi += (gu-ll)*size/n
    return lo, hi


def tabulate(model, task, path):
    rows = defaultdict(dict)
    with path.open() as f:
        for item in csv.DictReader(f):
            t, digest = float(item["t"]), item["text_sha256"]
            assert digest not in rows[t]
            rows[t][digest] = (int(item["label"]),float(item["logit_gap"]),float(item["local"]))
    assert set(rows) == set(DOSES) and len(rows[0])==128
    counts = []
    for dose in DOSES:
        assert rows[dose].keys()==rows[0].keys()
        sizes = [0,0]
        outcome = {key:[0,0] for key in ["plus_to_minus","minus_to_plus","lost","fixed"]}
        clean_plus = clean_correct = local_down = steered_plus = steered_correct = 0
        for digest, (y, g0, z0) in rows[0].items():
            y1,g1,z1=rows[dose][digest]
            assert y==y1 and y in [0,1] and g0!=0 and g1!=0, "An exact tie needs its own category."
            pred0, pred1 = int(g0>0), int(g1>0)
            clean_plus += pred0
            clean_correct += pred0==y
            steered_plus += pred1
            steered_correct += pred1==y
            assert dose == 0 or z1 != z0, "Resolve local ties before describing a strict increase."
            local_down += z1<z0
            sizes[y]+=1
            outcome["plus_to_minus"][y] += pred0==1 and pred1==0
            outcome["minus_to_plus"][y] += pred0==0 and pred1==1
            outcome["lost"][y] += pred0==y and pred1!=y
            outcome["fixed"][y] += pred0!=y and pred1==y
        assert sizes==[64,64]
        total = sum(sizes)
        a,b,l,g = [sum(outcome[key]) for key in ["plus_to_minus","minus_to_plus","lost","fixed"]]
        assert a+b==l+g and g-l==steered_correct-clean_correct and b-a==steered_plus-clean_plus
        lo,hi = paired_bounds(outcome["lost"],outcome["fixed"],sizes) if dose else (0.,0.)
        p_lo,p_hi = paired_bounds(outcome["plus_to_minus"],outcome["minus_to_plus"],sizes) if dose else (0.,0.)
        counts.append(dict(model=model,task=task,t=dose,docs=total,clean_plus=clean_plus,
                clean_minus=total-clean_plus,clean_correct=clean_correct,clean_wrong=total-clean_correct,
                plus_to_minus=a,minus_to_plus=b,correct_to_wrong=l,wrong_to_correct=g,
                local_below_clean=local_down,steered_plus=steered_plus,steered_correct=steered_correct,
                delta_plus_pp=100*(b-a)/total,delta_plus_low95_pp=100*p_lo,delta_plus_high95_pp=100*p_hi,
                delta_accuracy_pp=100*(g-l)/total,delta_accuracy_low95_pp=100*lo,delta_accuracy_high95_pp=100*hi))
    return counts


if __name__=="__main__":
    cells=[tabulate(m,t,HERE.parent/"models"/"results"/m/t/"rows.csv") for m,t in CELLS]
    with (HERE/"transitions.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(cells[0][0]))
        writer.writeheader()
        writer.writerows(row for cell in cells for row in cell)
    assert all(r["local_below_clean"] == (128 if r["t"] < 0 else 0) for cell in cells for r in cell)
    print(f"{sum(len(c) for c in cells)} cell-dose comparisons, no exact margin ties.")
