"""Fetch exact revisions. Large binaries and source texts stay in the cache."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

MODELS = {
    "smol": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
}
RAW = "https://raw.githubusercontent.com"
SST = f"{RAW}/clairett/pytorch-sentiment-classification/457ffd83de90a9d6d472d8ffc31bbffe40a8b236/data/SST2"
NEWS = f"{RAW}/mhjabreel/CharCnn_Keras/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    entries = {}
    for nickname, (repo, revision) in MODELS.items():
        for name in ["config.json","tokenizer.json","model.safetensors"]:
            entries[f"{nickname}/{name}"] = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    for split in ["train","test"]:
        entries[f"data/sst_{split}.tsv"] = f"{SST}/{split}.tsv"
        entries[f"data/news_{split}.csv"] = f"{NEWS}/{split}.csv"
    manifest = []
    for name, url in entries.items():
        path = args.cache / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            tmp = path.with_name(path.name + ".partial")
            subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", str(tmp)], check=True)
            tmp.replace(path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        manifest.append(dict(file=name, sha256=digest, bytes=path.stat().st_size, url=url))
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
