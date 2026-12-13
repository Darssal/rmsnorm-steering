"""Fetch pinned Qwen 1.5B Instruct files and verify Git blobs or Git LFS content."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DIGEST = {"config.json":"f81ead14ab072d65a07817f83a3ee0e5a1890d10",
          "tokenizer.json":"443909a61d429dff23010e5bddd28ff530edda00",
          "tokenizer_config.json":"07bfe0640cb5a0037f9322287fbfc682806cf672",
          "model.safetensors":"dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"}


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for name, expected in DIGEST.items():
        path = directory / name
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
        src = path if path.exists() else path.with_suffix(path.suffix + ".part")
        if src != path:
            subprocess.run(["curl", "-fLsS", "--retry", "3", url, "-o", str(src)], check=True)
        with src.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if len(expected) == 40:
            b = src.read_bytes()
            verified = hashlib.sha1(b"blob " + str(len(b)).encode()+ b"\0" + b).hexdigest()
        else:
            verified = sha
        if verified != expected:
            raise ValueError(f"Content verification failed for {name}")
        if src != path:
            src.replace(path)
        results.append(dict(file=name, bytes=path.stat().st_size, url=url, sha256=sha,
                            expected_upstream_digest=expected))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    args = ap.parse_args()
    manifest = fetch(args.cache / "qwen15i")
    args.manifest.write_text(json.dumps(manifest, indent=2)+"\n")
