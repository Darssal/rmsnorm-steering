"""Release a fixed convenience sample of unscored outputs without selecting by effect size."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
gen = root / 'generation'
records = list(csv.DictReader((gen / 'splits.csv').open()))
held_out = [r['sha256'] for r in records if r['role'] == 'test']
key = lambda prompt: hashlib.sha256(('rmsnorm-open-continuation-qualitative-v1/'+prompt).encode()).hexdigest()
chosen = sorted(held_out, key=key)[:3]
base = Path(__file__).resolve().parent
(base / 'selected_ids.txt').write_text('\n'.join(chosen)+'\n')
source = gen / 'outputs.jsonl'
if source.exists():
    trajectories = {(r['prompt_id'],r['arm']):r for r in map(json.loads, source.read_text().splitlines())}
    assert len(trajectories) == 3*len(held_out)
    blocks = ['# Examples from the three-arm generation experiment', '',
              'Three prompt IDs were fixed by salted hash order before decoding finished. The examples illustrate what the evaluator sees. They do not estimate event frequencies. Only newly generated text is presented.', '']
    for prompt in chosen:
        blocks += ['## '+prompt[:16], '']
        for arm in ('clean','native','frozen'):
            text = trajectories[prompt,arm]['continuation']
            blocks += ['**'+arm+'**', '', '> '+text.replace('\n','\n> ').strip() if text.strip() else '*(Empty continuation)*', '']
    (base / 'EXAMPLES.md').write_text('\n'.join(blocks))
print('\n'.join(chosen))
