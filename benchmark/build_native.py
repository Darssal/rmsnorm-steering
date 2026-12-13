"""Fetch hash-pinned public inputs and instrument the upstream llama2.c forward pass."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("STORIES_CACHE", HERE.parents[1] / "cache" / "stories"))
BASE = "https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb"
FILES = {
    "run.c": (BASE + "/run.c", "9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd"),
    "tokenizer.bin": (BASE + "/tokenizer.bin", "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
    "stories15M.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin", "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
    "uci331.zip": ("https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip", "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"),
}


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = CACHE / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Checksum mismatch: {path}")


def build():
    original = (CACHE / "run.c").read_text()
    begin = original.index("float* forward(")
    end = original.index("// ---", begin)
    forward = original[begin:end].replace("float* forward(", "float* hooked_forward(")
    marker = "        // attention rmsnorm"
    assert forward.count(marker) == 1
    forward = forward.replace(marker, """
        if (l == hook_layer && capture_pre != NULL) {
            memcpy(capture_pre, x, dim * sizeof(float));
            if (direction != NULL) {
                for (int i = 0; i < dim; i++) x[i] += additive_scale * direction[i];
            }
        }
""" + marker)
    marker = "        // key and value point"
    forward = forward.replace(marker, """
        if (l == hook_layer && capture_post != NULL)
            memcpy(capture_post, s->xb, dim * sizeof(float));
""" + marker)
    marker = "    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);"
    assert forward.count(marker) == 1
    # Dot only the two requested vocabulary rows. The original full forward above
    # remains available as a numerical oracle.
    forward = forward.replace(marker, """
    for (int j = 0; j < 2; j++)
        matmul(s->logits + word_ids[j], x, w->wcls + word_ids[j]*dim, dim, 1);
""")
    globals_decl = """
static Transformer model;
static Tokenizer tokenizer;
static int hook_layer = 3, word_ids[2];
static float *capture_pre, *capture_post, *direction, additive_scale;
"""
    source = original + globals_decl + forward + (HERE / "native_api.c").read_text()
    src = CACHE / "stories_hook.c"
    src.write_text(source)
    subprocess.run(["cc", "-DTESTING", "-O3", "-march=native", "-fno-math-errno",
                    "-fPIC", "-shared", str(src), "-lm", "-o", str(CACHE/"hooks.so")], check=True)


if __name__ == "__main__":
    fetch()
    build()
