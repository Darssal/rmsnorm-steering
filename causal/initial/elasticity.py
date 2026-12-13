"""Find the fraction of native RMS sensitivity needed to change a zero-dose output sign."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parent
rows = []
counts = {}
for source in sorted((root / 'results').glob('*/*/rows.csv')):
    with source.open() as f:
        local = list(csv.DictReader(f))
    native_neg = both_neg = 0
    for row in local:
        native, frozen = map(float, (row['native_derivative'], row['frozen_derivative']))
        native_neg += native < 0
        both_neg += max(native, frozen) < 0
        if native*frozen < 0:
            crossing = -frozen/(native-frozen)
            assert 0 < crossing < 1
            rows.append((row['model'],row['task'],row['sample_sha256'],frozen,native,crossing))
    counts[str(source.parent.relative_to(root / 'results'))] = (native_neg,both_neg)
assert sum(a for a,b in counts.values()) == 226
assert all(a == b for a,b in counts.values())
with (root / 'elasticity_crossings.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(('model','task','sha256','s_frozen','s_native','lambda_crossing'))
    writer.writerows(rows)
print(counts)
print('Sign-crossing fractions:', [round(r[-1],3) for r in rows])
