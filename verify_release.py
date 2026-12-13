"""Standard-library smoke check of scientific counts and paired continuation scoring."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
primary = [('smol', 'sst', 88), ('smol', 'news', 96), ('qwen','sst',3), ('qwen','news',39)]
for model, task, expected in primary:
    path = root / 'causal/initial/results' / model / task / 'rows.csv'
    with path.open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len({r['sample_sha256'] for r in rows}) == 128
    negative = [r for r in rows if float(r['native_derivative']) < -0.001]
    assert len(negative) == expected
    assert all(float(r['frozen_derivative']) < -0.001 for r in negative)

output_file = root/'generation/outputs.jsonl'
assessment = json.loads((root/'generation_eval/results.json').read_text())
assert assessment['input_sha256'] == hashlib.sha256(output_file.read_bytes()).hexdigest()
records = [json.loads(row) for row in output_file.read_text().splitlines()]
by_key = {(r['prompt_id'],r['arm']):r for r in records}
assert len(records)==len(by_key)==384
assert len({k[0] for k in by_key})==128
native = [r for r in records if r['arm']=='native']
assert len(native)==128 and sum(r['evaluated_steps'] for r in native)==2962
assert all(r['local_negative_steps']==r['actual_finite_negative_steps']==0 for r in native)
with (root/'generation_eval/scored.csv').open() as source:
    scores = {(r['prompt_id'],r['arm']):r for r in csv.DictReader(source)}
assert by_key.keys()==scores.keys()
for k,s in scores.items():
    assert hashlib.sha256(by_key[k]['continuation'].strip().encode()).hexdigest()==s['text_sha256']
flags=Counter()
for r in native:
    pid=r['prompt_id']
    clean=scores[pid,'clean']
    edited=scores[pid,'native']
    events=tuple(float(edited[m])-float(clean[m])<=-.10 for m in ('distilbert','vader'))
    flags[events]+=1
assert flags=={(True,True):8,(True,False):2,(False,True):25,(False,False):93}
print('Matched 4 primary denominators, 226 retained negative terminal slopes, 384 continuation rows, 2,962 native steps and the two scorers’ full event cross-tabulation.')
