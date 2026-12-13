# Outcome-labelled calibration of baselines

Use the same environment, cached corpus files, pinned model files and prompt-order results as the enclosing external replication. From the research-package root:

~~~sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python external/calibration/collect.py --cache "$STUDY_CACHE" --out "$STUDY_CACHE/outcome_calibration" --threads 2 --batch 8
diff external/calibration/splits.csv "$STUDY_CACHE/outcome_calibration/splits.csv"
OPENBLAS_NUM_THREADS=1 python external/calibration/evaluate.py --calibration "$STUDY_CACHE/outcome_calibration" --external-results external/results --out "$STUDY_CACHE/outcome_calibration"
OPENBLAS_NUM_THREADS=1 python external/calibration/redundancy.py --calibration "$STUDY_CACHE/outcome_calibration" --external-results external/results --out "$STUDY_CACHE/outcome_calibration"
python external/calibration/report.py --results "$STUDY_CACHE/outcome_calibration" --out "$STUDY_CACHE/outcome_calibration/RESULTS.md"
~~~

Collection recomputes the existing canonical probe and CAA directions using only the original documented training cohorts. Last-token interventions on the new training documents then provide signed finite-difference labels. The model weights and training-set checksums are shared with the enclosing external experiment. The collection step checks the angle against the earlier fitted directions to audit reconstruction and verifies zero-dose cache and local geometric agreement. The evaluator has no model dependency. It expects NumPy and SciPy and fits a ridge logistic model by Newton iteration using the specified fixed penalty and gradient convergence check. A separate synthetic fixture reproduced the combined-model coefficients with SciPy BFGS to within 2.1e-8.

The two canonical calibration cohorts are new. The 64 test documents per task are those of the previously analyzed external replication. The two orders supply paired outcomes for those same documents. No coefficients, feature transformations or penalty strengths are estimated from test outcomes. Earlier knowledge of test patterns motivated conducting this comparison; a further unopened cohort would separately test the resulting conclusions. Bootstrap intervals describe held-out document uncertainty given fixed selected directions and calibration fits.
