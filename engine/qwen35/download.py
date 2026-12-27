"""Download Qwen3.5-4B Q4_K_M (GGUF) and the official config / tokenizer files into models/qwen3.5-4b/.

    python engine/qwen35/download.py [--check]

Public files only, no access token, a generic client name. Every file is pinned to a repository revision and
checked: large files against the SHA256 the repository publishes for them, small ones against their git blob id.
Only GGUF and JSON / text files are fetched (no pickle). The Qwen organisation publishes no GGUF for this model
(checked 2026-12-26: its repositories are Qwen3.5-4B and Qwen3.5-4B-Base, safetensors only), so the GGUF is unsloth's.
"""
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "models" / "qwen3.5-4b"
MIN_FREE_GB = 30  # what must stay free on the drive after the download

GGUF = "Qwen3.5-4B-Q4_K_M.gguf"
FILES = [
    # (repository, revision, file, size, check kind, expected)
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "config.json", 3161,
     "blob", "557d961b205319c6a7da5f757f565b69b3967b7d"),
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "tokenizer_config.json", 16710,
     "blob", "eda48d3e75a8e59a8479ee4ec8b37f76e711d9c1"),
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "chat_template.jinja", 7756,
     "blob", "a585dec894e63da457d9440ec6aa7caa16d20860"),
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "tokenizer.json", 12807982,
     "sha256", "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
    ("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523", GGUF, 2740937888,
     "sha256", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
]


def digest(path, kind):
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "blob":
        h.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dst):
    """Download to dst, continuing a partial file."""
    have = dst.stat().st_size if dst.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib", "Range": f"bytes={have}-"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206:
            have = 0
        with open(dst, "ab" if have else "wb") as f:
            t, n = time.time(), have
            for b in iter(lambda: r.read(1 << 20), b""):
                f.write(b)
                n += len(b)
                if time.time() - t > 30:
                    t = time.time()
                    print(f"  {n / 1e6:.0f} MB", flush=True)


def main():
    check_only = "--check" in sys.argv
    DEST.mkdir(parents=True, exist_ok=True)
    record, bad = [], 0
    for repo, rev, name, size, kind, want in FILES:
        dst = DEST / name
        if not (dst.exists() and dst.stat().st_size == size and digest(dst, kind) == want):
            if check_only:
                print(f"MISSING OR WRONG {name}")
                bad += 1
                continue
            free = shutil.disk_usage(DEST).free / 2**30
            if free - size / 2**30 < MIN_FREE_GB:
                print(f"STOP: {free:.1f} GB free, {name} would leave less than {MIN_FREE_GB} GB")
                return 2
            part = DEST / (name + ".part")
            for attempt in range(5):
                try:
                    fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{name}", part)
                    break
                except Exception as e:  # a dropped connection: continue the partial file
                    print(f"  retry {attempt + 1}: {type(e).__name__}: {e}", flush=True)
                    time.sleep(5)
            if part.stat().st_size != size or digest(part, kind) != want:
                print(f"HASH MISMATCH {name}: kept as {part.name}, not used")
                bad += 1
                continue
            part.replace(dst)
        print(f"OK {name} {size / 1e6:.1f} MB", flush=True)
        record.append(dict(repo=repo, revision=rev, path=name, size=size, check=kind, digest=want))
    if not check_only and not bad:
        (DEST / "_download.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("QWEN35_DOWNLOAD_DONE" if not bad else f"QWEN35_DOWNLOAD_FAILED {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
