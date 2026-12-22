"""Download the Kaggle solar-panel dataset, drop exact duplicates, split 80/10/10 per class.

Usage:
    Laptop (needs kaggle.json):  python scripts/prepare_data.py
    Kaggle notebook (no key):    python prepare_data.py /kaggle/input/solar-panel-images /kaggle/working/data
Output: <out>/{train,val,test}/<class>/*.jpg and a class-count printout.
"""
import hashlib, random, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

SLUG = "pythonafroz/solar-panel-images"  # verify on kaggle.com; change here if it differs
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data")
EXT = {".jpg", ".jpeg", ".png"}

if not RAW.exists():
    subprocess.run(["kaggle", "datasets", "download", "-d", SLUG, "-p", str(RAW), "--unzip"], check=True)

seen, items = set(), []
for p in sorted(RAW.rglob("*")):
    if p.suffix.lower() not in EXT:
        continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen:  # ponytail: exact dupes only; near-dupes need perceptual hashing
        continue
    seen.add(h)
    items.append((p, p.parent.name.lower().replace(" ", "_").replace("-", "_")))

random.seed(42)
random.shuffle(items)
by_cls = {}
for p, c in items:
    by_cls.setdefault(c, []).append(p)

for c, files in by_cls.items():
    n = len(files)
    cuts = {"train": files[: int(.8 * n)], "val": files[int(.8 * n): int(.9 * n)], "test": files[int(.9 * n):]}
    for split, fs in cuts.items():
        d = OUT / split / c
        d.mkdir(parents=True, exist_ok=True)
        for f in fs:
            shutil.copy(f, d / f.name)

print("classes:", Counter({c: len(f) for c, f in by_cls.items()}))
print("Check the class names above match src/rules.yaml keys!")
