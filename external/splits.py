"""Freeze disjoint text/truncated-token splits for the prompt-order replication."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
from run import select as primary_select

LABELS = {"sst": ("positive", "negative"), "news": ("sports", "business")}
START = {"sst": "Classify the sentiment of this review.", "news": "Classify the topic of this headline."}
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def digest(s):
    return hashlib.sha256(" ".join(s.lower().split()).encode()).hexdigest()


def records(path, task):
    with path.open() as f:
        if task == "sst":
            return [(r[0], int(r[1])) for r in csv.reader(f, delimiter="\t") if r]
        return [(r[1], int(r[0]=="2")) for r in csv.reader(f) if r[0] in ("2", "3")]


def prompt_ids(tokenizer, text, task, swapped):
    labels = LABELS[task]
    if swapped:
        labels = labels[::-1]
    # Decode the selected prefix before formatting, so cross-boundary token merges follow the codec.
    body = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False).ids[:32], skip_special_tokens=False)
    user = f"{START[task]} Answer with exactly one word: {labels[0]} or {labels[1]}.\n\n{body}"
    rendered = f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer.encode(rendered, add_special_tokens=False).ids


def allocate(cache, tokenizer, task):
    source = {}
    manifests = json.loads((ROOT / "models" / "inputs.json").read_text())
    paths = {x["file"]: x["sha256"] for x in manifests}
    for split in ("train", "test"):
        rel = "data/" + (f"sst_{split}.tsv" if task == "sst" else f"news_{split}.csv")
        with (cache / rel).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == paths[rel]
        source[split] = records(cache / rel, task)
    def key(s):
        return tuple(tokenizer.encode(s, add_special_tokens=False).ids[:32])
    main = primary_select(cache, task)
    seen_ids = {row[1] for row in main}
    seen_prefix = {key(row[2]) for row in main}
    test_ids = {digest(s) for s,_ in source["test"]}
    test_prefix = {key(s) for s,_ in source["test"]}
    rng = np.random.default_rng(78411)
    rows = []
    for role, n in (("probe",24), ("steer",16), ("test",32)):
        split = "test" if role == "test" else "train"
        count = [0,0]
        for i in rng.permutation(len(source[split])):
            s,y = source[split][i]
            if count[y] == n:
                continue
            h, tokens = digest(s), key(s)
            if h in seen_ids or tokens in seen_prefix:
                continue
            if split != "test" and (h in test_ids or tokens in test_prefix):
                continue
            seen_ids.add(h)
            seen_prefix.add(tokens)
            count[y] += 1
            rows.append(dict(task=task, role=role, sha256=h, y=y, text=s))
            if min(count) == n:
                break
        assert count == [n,n]
    return rows


def freeze(cache, target):
    tok = Tokenizer.from_file(str(cache/"qwen15i"/"tokenizer.json"))
    rows = [r for task in LABELS for r in allocate(cache, tok, task)]
    clean = [{k:v for k,v in r.items() if k != "text"} for r in rows]
    with target.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(clean[0]))
        w.writeheader()
        w.writerows(clean)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    freeze(args.cache, args.out)

