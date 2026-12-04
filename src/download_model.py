# -*- coding: utf-8 -*-
"""断点续传下载 bert-base-uncased（国内走 hf-mirror，避开 HF 主站被墙）。"""
import os
import time
import urllib.request

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "bert-base-uncased")
FILES = {
    "config.json": 570,
    "tokenizer_config.json": 48,
    "vocab.txt": 231508,
    "tokenizer.json": 466062,
    "model.safetensors": 440449216,
}
BASE = "https://hf-mirror.com/bert-base-uncased/resolve/main/"


def download(name, total):
    out = os.path.join(D, name)
    got = os.path.getsize(out) if os.path.exists(out) else 0
    if got >= total:
        print("skip", name, got, flush=True)
        return
    for attempt in range(20):
        got = os.path.getsize(out) if os.path.exists(out) else 0
        if got >= total:
            break
        req = urllib.request.Request(BASE + name, headers={"Range": "bytes=%d-" % got})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(out, "ab") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if got % (20 << 20) < (1 << 20):
                        print("  %s %.1f/%.1f MB" % (name, got / 1e6, total / 1e6), flush=True)
        except Exception as e:
            print("  retry", name, got, repr(e)[:80], flush=True)
            time.sleep(2)
    print("done", name, os.path.getsize(out), flush=True)


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    for k, v in FILES.items():
        download(k, v)
    print("ALL DONE", flush=True)
