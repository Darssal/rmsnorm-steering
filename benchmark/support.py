"""Post-hoc support diagnostics from recorded held-out geometry; no model refit."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
groups = defaultdict(list)
with (HERE/'predictions.csv').open() as f:
    for row in csv.DictReader(f):
        groups[int(row['k']),int(row['seed'])].append(row)

diagnostics = []
for (k,seed),rows in sorted(groups.items()):
    def values(name):
        return np.array([float(r[name]) for r in rows])
    a,b,u = values('a'),values('b'),values('u')
    eta = 288e-5 / values('h_norm')**2
    projection_sq = (a*a - 2*b*a*u + u*u)/(1-b*b)
    required_sq = 2*b*(1+eta)/(1+b)
    # A = c^T[(1+eta)I - xx^T]v; distance to the orthogonal great sphere
    # is asin(A/||[(1+eta)I - xx^T]v||) when A is positive.
    A = values('A')
    gnorm_readout = np.sqrt((1+eta)**2 - (1+2*eta)*u*u)
    gnorm_steer = np.sqrt((1+eta)**2 - (1+2*eta)*a*a)
    c_deg = np.rad2deg(np.arcsin(np.clip(A/gnorm_readout,-1,1)))
    v_deg = np.rad2deg(np.arcsin(np.clip(A/gnorm_steer,-1,1)))
    diagnostics.append(dict(k=k,seed=seed,n=len(rows),r2_min=projection_sq.min(),
                            r2_median=np.median(projection_sq),r2_max=projection_sq.max(),
                            threshold_min=required_sq.min(),threshold_max=required_sq.max(),
                            passed_radius_count=int((projection_sq>required_sq).sum()),
                            negative_count=int((A<0).sum()),eta_min=eta.min(),eta_max=eta.max(),
                            epsilon_changed_initial_sign=int((np.sign(A)!=np.sign(b-a*u)).sum()),
                            signed_readout_radius_deg_min=c_deg.min(),
                            signed_steer_radius_deg_min=v_deg.min()))
with (HERE/'support.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,diagnostics[0].keys())
    w.writeheader()
    w.writerows(diagnostics)
r=next(x for x in diagnostics if x['k']==16 and x['seed']==7)
text=f"""# Plane-energy diagnostic

For k=16 per class and seed 7, the largest projected energy was {100*r['r2_max']:.2f}% and the smallest threshold was {100*r['threshold_min']:.2f}%. There were {r['passed_radius_count']}/{r['n']} passes. Setting the stabilizer to zero changed the sign in {r['epsilon_changed_initial_sign']} cases.

The minimum readout and steering angular margins were {r['signed_readout_radius_deg_min']:.2f} and {r['signed_steer_radius_deg_min']:.2f} degrees. See support.csv for the other directions.
"""
(HERE/'SUPPORT.md').write_text(text,encoding='utf8',newline='\n')
