# A forward-pass margin certificate for pre-norm residual chains

**Claim.** Consider a single input intervention \(h_0(t)=x+t v\), with unit \(x,v,c\). Let \(h_{i+1}=h_i+F_i(n(h_i))\), \(n(h)=h/\|h\|\), and \(g(t)=c^\top n(h_L(t))\). Each branch is differentiable at its unperturbed input, and every unperturbed state is nonzero. Define at \(t=0\)
\[
r_i=\|h_i\|,\quad P_i=I-n(h_i)n(h_i)^\top,\quad
k_i=\|DF_i(n(h_i))\|_{\rm op}/r_i.
\]
Any known upper bound on \(k_i\) can replace the exact value. Set
\[
D_0=0,\qquad D_{i+1}=(1+k_i)D_i+k_i\|P_iv\|.
\]
With \(s=c^\top P_Lv\) and \(B=\|P_Lc\|D_L\),
\[
s-B\ \le\ r_Lg'(0)\ \le\ s+B.
\]
Thus \(|s|>B\) certifies the endpoint sign as \(\operatorname{sign}(s)\). If this agrees with \(\operatorname{sign}(c^\top P_0v)\), the local sign survives. If the signs differ, the endpoint reverses it. Otherwise the certificate abstains. The conditions use unperturbed forward states and branch Jacobian norm bounds, independent of the measured intervention outcome. This is a certificate for an infinitesimal single injection; multiple injections give extra source terms in the tangent recurrence.

**Proof.** Write \(q_i=dh_i/dt|_0\) and \(A_i=DF_i(n(h_i))P_i/r_i\), so \(q_0=v\) and \(q_{i+1}=(I+A_i)q_i\). The identity term is the residual bypass. With \(e_i=q_i-v\),
\[
\|e_{i+1}\|=\|(I+A_i)e_i+A_i v\|
 \le(1+k_i)\|e_i\|+k_i\|P_iv\|.
\]
Induction gives \(\|e_L\|\le D_L\). The normalized readout obeys \(r_Lg'(0)=c^\top P_L(v+e_L)\), and \(|c^\top P_Le_L|\le B\). For zero Jacobians, \(D_L=0\) and this endpoint sign is exact for any nonzero \(s\), even when constant branch offsets change the endpoint direction.

For an explicit certified reversal, take \(c=e_1,\ v=(1/2,\sqrt3/2),\ x=(\cos(-0.01),\sin(-0.01))\), and a single constant branch \(F(h)=0.1e_2\). Then \(D_1=0\). The initial angle is negative and the endpoint angle is strictly between zero and \(\pi/3\), so the exact angular derivative changes from positive to negative. The test suite checks both strict inequalities. This example gives a certified reversal while keeping the transformed readout and bypass explicit.

**Empirical coverage.** We used the same 20 random networks and 5,120 stress-distribution inputs as the accompanying propagation study, with pre-norm blocks and single injection. Values are observed fractions of initial signs certified to survive. Brackets give 95% bootstrap intervals across network-and-input seeds. A negative input has a negative initial derivative; 1,480 of the 5,120 inputs qualified. The matrix spectral norm used for each \(k_i\) was computed by SVD.

| Branch strength | Depth | Fraction certified [95% CI] | Fraction of negative inputs certified | Observed sign reversal |
|---|---:|---:|---:|---:|
| 0.01 | 8 | 0.918 [0.911, 0.926] | 0.849 | 0.004 |
| 0.05 | 4 | 0.718 [0.705, 0.732] | 0.396 | 0.011 |
| 0.05 | 8 | 0.000 [0.000, 0.000] | 0.000 | 0.018 |
| 0.25 | 1 | 0.609 [0.592, 0.626] | 0.053 | 0.033 |
| 0.25 | 8 | 0.000 [0.000, 0.000] | 0.000 | 0.241 |
| 1.00 | 8 | 0.000 [0.000, 0.000] | 0.000 | 0.392 |

Added strengths 0.01 and 0.05 test the small-mixing regime of the bound. Across both distributions, all 327,680 derivative intervals (20 seeds × 2 distributions × 256 inputs × 4 strengths × 8 layers) contained the independently propagated exact tangent result at floating-point tolerance. No case certified an incorrect sign. The table displays a limitation of multiplicative norm bounds: at strength 0.05 and depth eight, the certificate was silent on every stress-distribution input even though 98.2% of true endpoint signs agreed with the local prediction. In this study it certified no reversals. Trained-model branch Jacobian upper bounds and coverage remain to be measured; estimated singular values from a few power iterations alone do not certify an upper bound. The statement applies to the single-vector residual chain above. Token-mixing models require a joint-state Jacobian or an independently justified reduction.

**Reproduction.** From the same directory run

~~~sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python certificate.py --out /tmp/rmsnorm-certificate
~~~

The script asserts the interval inclusion and compares each certified sign with an independent tangent propagation. The CSVs preserve both per-seed counts and aggregate coverage.

