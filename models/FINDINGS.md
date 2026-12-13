# A local RMSNorm identity and a separate downstream test

Two public base models received a last-token residual intervention halfway through the network. We evaluated a review-sentiment task on the SST binary split and sports-versus-business topic classification on AG News headlines. Within each task, the two models saw the same 128 held-out documents. Direction estimation, probe fitting and testing used disjoint documents. The primary steering direction used 16 source documents per class.

| Model and task | Probe AUROC | Clean output AUROC | Angle | Local initial declines | Terminal initial declines | Local–terminal slope Spearman ρ [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| SmolLM2-135M, SST | .808 | .805 | 77.4° | 0/128 | 88/128 | −.384 [−.531, −.222] |
| SmolLM2-135M, AG News | .924 | .333 | 82.0° | 0/128 | 96/128 | .175 [.010, .342] |
| Qwen2.5-0.5B, SST | .946 | .972 | 76.7° | 0/128 | 3/128 | −.251 [−.427, −.072] |
| Qwen2.5-0.5B, AG News | .942 | .820 | 79.0° | 0/128 | 39/128 | −.649 [−.749, −.529] |

The epsilon-aware local formula agreed with measured probe scores to within 1.81×10⁻⁷ across 4,096 model–document–dose observations. At the primary direction, the 95% Wilson upper confidence bound on initial local decline prevalence is 2.91% within each cell. All four local sign classifiers predicted gain for every held-out document. Their sign accuracy therefore matched the constant-gain baseline in each cell. The decrease and dip phases were empty in the primary setting. Peak-then-decline counts in the four cells were 127, 128, 0 and 128. All other primary trajectories were monotone increasing.

The measured terminal endpoint is a forced-choice next-token logit gap. Local and output slopes showed negative rank correlation in all three cells with clean output AUROC above .8. For SmolLM2 on AG News, the output margin ordered sports and business examples below chance (AUROC .333, interval [.242, .429]). That cell cannot support a claim about semantic topic control. A centered dose step of .001 and a forward dose of .05 yielded the same output direction on 96.9%–99.2% of documents per cell. Confidence intervals for rank statistics resample documents within label strata and condition on the primary direction.

## Direction variability and a measured dip

For each model and task we derived 41 directions by resampling the original steering pool. All 164 directions had acute angles to their corresponding probe. We screened 20,992 correlated model–direction–document triples. Exactly one triple satisfied the initial decline criterion. It was a dip on SmolLM2/SST, with four examples per class in the direction estimate and an angle of 89.23°. Replaying the actual model, the normalized probe moved from −0.04282466 to −0.04284662 at the predicted turning dose 0.03370, then returned above baseline by dose 0.06741. Its logit margin continued falling beyond the predicted probe minimum. No triple had a monotone-decrease trajectory. The repeated direction draws reuse documents, so this screen is descriptive and does not yield a binomial population prevalence estimate.

Across 20 draws with 16 examples per class, the median [minimum, maximum] local–terminal slope correlations were −.243 [−.560, .192] for SmolLM2/SST, .189 [−.412, .367] for SmolLM2/AG News, .120 [−.607, .478] for Qwen/SST and −.759 [−.834, −.426] for Qwen/AG News. This variability limits any conclusion about the sign of the association across draws.

The primary endpoint gradient from backpropagation agreed with the independent centered-directional-difference rankings to Spearman ρ > .9999 in each cell. Projecting the intervention tangent to the fixed-norm sphere at the site changed only 1, 1, 0 and 1 terminal derivative signs across the four groups, respectively. Median cosines between local probe and terminal gradient were −.013, −.026, .051 and .034. These results characterize infinitesimal changes at the intervention site.

See the dose-level CSVs, per-direction CSVs, confidence intervals, and replayed rare-event trajectories under `results/`. The PDF and PNG plot use independent axes in each panel to show local probe slope versus measured output slope at the same relative dose.

The evidence supports local accuracy and a separation from terminal prediction for these prompts and interventions. A larger scale, genuinely independent data collection, multiple prompt formats and a behavior-level endpoint are needed for broader claims.
