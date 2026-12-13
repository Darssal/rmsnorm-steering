"""Fetch pinned classifier, lexicon/rules and external validation data into a cache."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

BERT="https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/resolve/714eb0fa89d2f80546fda750413ed43d93601a13/"
VADER="https://raw.githubusercontent.com/cjhutto/vaderSentiment/44fc044cd877310ee8278a0eadf34bcd50d41d06/vaderSentiment/"
FILES={
    "bert/config.json":(BERT+"config.json","b57fe5dfcb8ec3f9bab35ed427c3434e3c7dd1ba"),
    "bert/vocab.txt":(BERT+"vocab.txt","fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
    "bert/tokenizer_config.json":(BERT+"tokenizer_config.json","3ed34255a7cb8e6706a8bb21993836e99e7b959f"),
    "bert/model.safetensors":(BERT+"model.safetensors","7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa"),
    "vader/vaderSentiment.py":(VADER+"vaderSentiment.py","5cc545f33863ca9fba6f13e5c66495e100e2aa11"),
    "vader/vader_lexicon.txt":(VADER+"vader_lexicon.txt","6059e7ee6c2ad9f8acdd534c6bd09eb6d9bfcc3b"),
    "vader/emoji_utf8_lexicon.txt":(VADER+"emoji_utf8_lexicon.txt","5e1a91b2b957ae6051ae68a2829eb262fe979e27"),
    "uci331.zip":("https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip","afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343")
}


def fetch(cache):
    manifest=[]
    for name,(url,expected) in FILES.items():
        dest=cache/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        src=dest if dest.exists() else dest.with_suffix(dest.suffix+".part")
        if src != dest:
            subprocess.run(["curl","-fsSL","--retry","3",url,"-o",str(src)],check=True)
        with src.open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        if len(expected)==40:
            raw=src.read_bytes()
            check=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        else:
            check=sha
        if check != expected:
            raise RuntimeError(f"Pinned input failed verification: {name}")
        if src!=dest:
            src.replace(dest)
        manifest.append(dict(path=name,url=url,upstream_digest=expected,sha256=sha,bytes=dest.stat().st_size))
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(fetch(a.cache),indent=2)+"\n")
