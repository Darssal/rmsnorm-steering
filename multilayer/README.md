# Multilayer propagation and intervention order

## Experimental question

Can the sign of an infinitesimal change at the normalization following an input intervention predict the sign of the change several residual blocks later? The endpoint is a fixed linear readout of a normalized synthetic state. No training or token generation is involved.

Let \(n(x)=x/\|x\|\). In units \(x=h/\sqrt d\), the block in the proposal, with unit gain and zero epsilon, is \(n(x+\lambda W n(x))\). We also simulate \(x+\lambda W n(x)\), the residual arrangement of a pre-norm block with a single linear branch. The branch excludes attention and nonlinear MLPs. For both architectures the common endpoint after \(L\) blocks is \(c^\top n(x_L)\). Repeating the final normalization of the already normalized architecture preserves the readout.

## Design and estimands

- Dimension 32. The readout is \(c=e_1\) and the steering direction is \(v=(e_1+\sqrt3e_2)/2\), so \(\theta=60^\circ\). We fix these directions for all comparisons.
- For each of 20 independent seeds, draw 8 independent matrices with entries \(N(0,1/32)\) and 256 inputs per distribution. Reuse matrices and inputs across architecture, residual strength and injection schedules for paired comparisons. The input distributions are uniform on the sphere and a stress distribution with exactly 90% squared norm in the \((c,v)\) plane. The latter has an independent uniform azimuth and uniform unit direction in the orthogonal subspace.
- Strengths \(\lambda\in\{0,.25,1\}\); depths \(L\in\{1,2,4,8\}\). The once-only intervention adds \(t\|x_0\|v\) before the first block. The repeated intervention adds \(t\|x_i(t)\|v\) before every block, including the first. Results concern the derivative at \(t=0\).
- The prediction is the sign of the initial local derivative \(c^\top(I-x_0x_0^\top)v\) for unit \(x_0\). Ground truth is the sign of the endpoint derivative for that intervention schedule. A negative endpoint derivative is an event. Balanced accuracy averages recall for negative and positive endpoints. Negative precision measures how often a predicted negative is actually negative. We report always-positive accuracy to expose class imbalance.
- Apply \(Dn(x)[z]=(I-n(x)n(x)^\top)z/\|x\|\) through the entire network. Verify against symmetric central differences, step \(10^{-5}\), on the first eight examples per seed and distribution for every condition. Maximum absolute discrepancy is \(2.20\times10^{-8}\) across 15,360 comparisons, including paired controls. The two signs agree algebraically at depth zero.
- Pooled confusion counts across seeds give the point estimate. Intervals are percentile 95% intervals from 2,000 draws of whole seed clusters, with replacement. Each cluster carries both its network and its prompt draw. Comparisons in the table are descriptive. Missing metrics have an empty denominator. Confidence intervals are omitted when any bootstrap draw has an empty denominator.

## Propagation results

The 90%-plane stress distribution supplied 5,120 prompts; 28.9% had a negative local derivative. With a single injection, balanced accuracy at depth 8, followed by the conditional probability that a predicted negative survives to that depth, was as follows.

| Architecture | Residual strength | Balanced accuracy [95% CI] | Negative precision [95% CI] |
|---|---:|---:|---:|
| Outer-normalized | 0.25 | 0.905 [0.886, 0.924] | 0.728 [0.615, 0.832] |
| Pre-norm | 0.25 | 0.847 [0.817, 0.868] | 0.177 [0.078, 0.289] |
| Outer-normalized | 1 | 0.496 [0.427, 0.565] | 0.422 [0.250, 0.598] |
| Pre-norm | 1 | 0.433 [0.375, 0.515] | 0.098 [0.033, 0.181] |

All zero-weight controls had perfect sign agreement. At weak residual strength the local sign retained information, although in the pre-norm case the unconditional endpoint-negative rate fell to 5.4% and only 17.7% of predicted negatives persisted. Under strong mixing, neither architecture's balanced accuracy at depth eight was distinguishable from 0.5 by the cluster intervals. With repeated injection at strength one, depth-eight balanced accuracy was 0.533 [0.459, 0.629] (outer-normalized) and 0.416 (pre-norm, interval undefined in some bootstrap draws). Repeated injection changes the intervention being tested, as each downstream layer receives additional dose.

Among all 5,120 isotropic inputs, none had a negative local derivative; local negatives are rare in this setup. Yet at depth 8 and strength one the fraction of negative endpoint derivatives was 42% in outer-normalized blocks and 25% in pre-norm blocks with one injection. Under these conditions the local predictor always predicts positive. Neither the naturally rare negative rate nor the enriched rate estimates frequency in a trained transformer.

## Exact counterexamples

Let \(x\) be a fixed unit vector with a nonzero local derivative, \(P_x=I-xx^\top\), and choose a linear pre-norm branch \(W=-2P_x\) at strength one. Then \(y=x+Wn(x)=x\). Its direction derivative along \(v\) is \(v-2P_xv\). The derivative of the final normalized readout is exactly \(-c^\top P_xv\). An additional outer normalization gives the same result. Taking \(x=(c+v)/\|c+v\|\) explicitly reverses a local backfire after one layer.

**Even an arbitrarily weak block can flip a near-boundary input.** Fix \(c=e_1,\ v=(b,s)\), \(0<b<1,\ s=\sqrt{1-b^2}\), and set \(W=\delta e_2e_1^\top\). At \(x=c\), the original derivative vanishes. After one block, \(y=e_1+\delta e_2\), \(Dy[v]=v\), and the normalized endpoint derivative equals
\[
\frac{b\delta^2-s\delta}{(1+\delta^2)^{3/2}}.
\]
For \(0<\delta<s/b\) it is negative and stays negative near \(x=c\) by continuity. At \(x=(\cos\phi,\sin\phi)\) with \(\phi<0\) sufficiently small, the initial derivative \(\sin\phi\sin(\phi-\theta)>0\). For \(\delta<0\) the same construction with sufficiently small \(\phi>0\) reverses a negative derivative. Thus any universal sign-transfer guarantee for all inputs fails even for arbitrarily small \(\|W\|\); margin or network structure assumptions are needed. The code checks the boundary formula and both signs for two scales.

**A sufficient margin for one-block sign preservation.** With unit input \(x\), unit directions \(c,v\), and \(y=x+Wx\ne0\), denote the local and endpoint slopes by \(m=c^\top P_xv\) and \(m_1\). Write \(P_y=I-n(y)n(y)^\top\) and let \(\eta=\|W\|_{op}\). The chain rule gives
\[
\left|\|y\|m_1-m\right|
\le \|P_y-P_x\|_{op}+\|P_yc\|\eta\|P_xv\|
\le \min(1,\eta)+\eta\sqrt{1-(x^\top v)^2}.
\]
The first term is the sine of the angle between the two lines, equal to the distance from \(x\) to the line through \(y\), at most \(\|x-y\|\le\eta\). The second term bounds the branch's directional derivative. If the absolute local margin exceeds the right side, one block preserves its sign. The weak-block construction shows why a uniform guarantee without a margin fails. This bound is conservative and only applies to the specified linear branch and unit input.

## Interleaved order

Let \(x,p,q\) be unit vectors and define \(T_{p,a}(x)=n(x+ap)\) wherever defined. Positive homogeneity gives the exact ordered responses
\[
T_{q,b}(T_{p,a}(x))=n(x+ap+b\|x+ap\|q),\qquad
T_{p,a}(T_{q,b}(x))=n(x+bq+a\|x+bq\|p).
\]
The inner normalization rescales the *next* intervention relative to the previous one. For equal doses \(a=b=t\) near zero, subtracting the two and expanding gives
\[
t^2((x^\top p)q-(x^\top q)p)+O(t^3).
\]
Indeed the two unnormalized arguments share the same first-order term \(t(p+q)\). At second order the difference is the displayed vector, which is already orthogonal to \(x\), so the final normalization preserves it to this order. Particular choices, including identical directions at identical doses, can give zero difference.

Across 2,048 independent Gaussian-normalized triplets in 32 dimensions the maximum componentwise discrepancy between direct composition and the exact difference was \(3.34\times10^{-16}\) or smaller over seven doses. The mean Euclidean order gap fell from 0.0022405 at \(t=.1\) to 0.0005521 at \(t=.05\), close to the fourfold drop predicted by the quadratic term. At \(t=.00625\) it was \(8.58\times10^{-6}\). Removing the intermediate normalization left an order gap below \(3.0\times10^{-16}\). This identity applies to sequentially normalized additions, while the propagation experiment separately tests learned-block surrogates.

## Reproduction

Python 3 and NumPy are sufficient. From this directory run

~~~sh
OPENBLAS_NUM_THREADS=1 python propagation.py --out /tmp/rmsnorm-reproduction
~~~

The script asserts exact control behavior and small finite-difference error. The saved configuration records the seeds and NumPy version. The per-seed CSV preserves confusion counts, the summary CSV includes point estimates and cluster intervals, and the order CSV records the scaling experiment.

