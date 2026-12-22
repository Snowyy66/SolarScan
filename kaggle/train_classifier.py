"""Runs ON Kaggle (GPU). v2 classifier for the 6 conditions.
Changes vs train.py: near-duplicate images are grouped and kept on ONE side of the split (no leakage),
only 2 light models, temperature calibration on the val set, stronger augmentation.
Outputs in /kaggle/working: <model>.pth, classes.json, calib.json, results.json, split.json"""
import hashlib, json, random
from pathlib import Path
import numpy as np, timm, torch, torch.nn as nn
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

OUT = Path("/kaggle/working")
EXT = {".jpg", ".jpeg", ".png"}
EPOCHS, BS, SIZE, CAP, NEAR = 25, 32, 256, 700, 5  # NEAR = max dHash bit difference to call two images "the same"
dev = "cuda"
random.seed(42); torch.manual_seed(42); np.random.seed(42)


def dhash(p):
    im = Image.open(p); im.draft("L", (64, 64))
    a = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).flatten()), 2)


# ---- 1. read files, drop exact dupes, label = parent folder ----
seen, files = set(), []
for p in sorted(Path("/kaggle/input").rglob("*")):
    if p.suffix.lower() not in EXT:
        continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen:
        continue
    seen.add(h)
    files.append((str(p), p.parent.name.lower().replace(" ", "_").replace("-", "_")))
print("files after exact dedupe:", len(files))

# ---- 2. group near-duplicates (union-find on dHash distance <= NEAR) ----
hashes = [dhash(p) for p, _ in files]
parent = list(range(len(files)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i


H = np.array(hashes, dtype=np.uint64)
for i in range(len(H)):
    d = H[i + 1:] ^ H[i]
    # popcount of 64-bit ints
    bits = np.unpackbits(d.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
    for j in np.nonzero(bits <= NEAR)[0]:
        parent[find(i)] = find(i + 1 + int(j))
groups = {}
for i, (p, c) in enumerate(files):
    groups.setdefault(find(i), []).append((p, c))
# a group whose members carry different labels is label noise: drop it
clean_groups = [g for g in groups.values() if len({c for _, c in g}) == 1]
print(f"near-dup groups: {len(groups)}; dropped {len(groups) - len(clean_groups)} with conflicting labels")

# ---- 3. cap big classes, stratified group split 80/10/10 ----
by_cls = {}
for g in clean_groups:
    by_cls.setdefault(g[0][1], []).append(g)
classes = sorted(by_cls)
split = {"train": [], "val": [], "test": []}
for ci, c in enumerate(classes):
    gs = by_cls[c]; random.shuffle(gs)
    total = min(sum(len(g) for g in gs), CAP)
    n = 0
    for g in gs:
        if n >= total:
            break
        name = "train" if n < .8 * total else "val" if n < .9 * total else "test"
        split[name] += [(p, ci) for p, _ in g]
        n += len(g)
print("SPLIT SIZES:", {k: len(v) for k, v in split.items()}, "classes:", classes)
# self-check: no image group may appear in two splits
where = {}
for name, items in split.items():
    for p, _ in items:
        where[p] = name
for g in clean_groups:
    s = {where[p] for p, _ in g if p in where}
    assert len(s) <= 1, "leakage: a near-duplicate group spans splits"
json.dump(classes, open(OUT / "classes.json", "w"))
json.dump(split, open(OUT / "split.json", "w"))

# ---- 4. data loaders ----
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.5, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomRotation(20), T.RandomPerspective(0.3, 0.4), T.ColorJitter(0.4, 0.4, 0.4, 0.05),
                      T.RandomApply([T.GaussianBlur(5)], 0.3), T.ToTensor(), norm])
tf_eval = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), norm])


class DS(Dataset):
    def __init__(s, items, tf): s.items, s.tf = items, tf
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        p, y = s.items[i]
        im = Image.open(p); im.draft("RGB", (SIZE * 2, SIZE * 2))
        return s.tf(im.convert("RGB")), y


def loader(name, tf, shuffle):
    return DataLoader(DS(split[name], tf), BS, shuffle=shuffle, num_workers=4)


dl_tr, dl_va, dl_te = loader("train", tf_train, True), loader("val", tf_eval, False), loader("test", tf_eval, False)
cnt = np.bincount([y for _, y in split["train"]], minlength=len(classes))
weights = torch.tensor(cnt.sum() / (len(classes) * np.maximum(cnt, 1)), dtype=torch.float).to(dev)


def logits_of(m, dl):
    m.eval(); L, ys = [], []
    with torch.no_grad(), torch.autocast("cuda"):
        for x, y in dl:
            L.append(m(x.to(dev)).float().cpu()); ys += y.tolist()
    return torch.cat(L), ys


def fit_temperature(L, ys):
    """One number T so that softmax(logits / T) confidence matches real accuracy."""
    t = torch.zeros(1, requires_grad=True); y = torch.tensor(ys)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad(); l = nn.functional.cross_entropy(L / t.exp(), y); l.backward(); return l
    opt.step(closure)
    return float(t.exp())


results, calib = {}, {}
for tag, arch in [("mobilenetv3", "mobilenetv3_large_100"), ("efficientnet_b0", "efficientnet_b0")]:
    print("=== training", tag)
    m = timm.create_model(arch, pretrained=True, num_classes=len(classes)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3 if tag == "mobilenetv3" else 5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, opt.param_groups[0]["lr"], total_steps=EPOCHS * len(dl_tr))
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    scaler = torch.amp.GradScaler()
    best = 0
    for ep in range(EPOCHS):
        m.train()
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast("cuda"):
                loss = loss_fn(m(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        L, ys = logits_of(m, dl_va)
        acc = float((L.argmax(1).numpy() == np.array(ys)).mean())
        print(f"{tag} epoch {ep + 1}/{EPOCHS} val_acc={acc:.4f}", flush=True)
        if acc >= best:
            best = acc; torch.save(m.state_dict(), OUT / f"{tag}.pth")
    m.load_state_dict(torch.load(OUT / f"{tag}.pth"))
    Lv, yv = logits_of(m, dl_va)
    calib[tag] = fit_temperature(Lv, yv)
    Lt, yt = logits_of(m, dl_te)
    ps = Lt.argmax(1).tolist()
    rep = classification_report(yt, ps, target_names=classes, output_dict=True, zero_division=0)
    results[tag] = {"best_val_acc": best, "test_acc": rep["accuracy"], "temperature": calib[tag], "report": rep,
                    "confusion_matrix": confusion_matrix(yt, ps).tolist()}
    print(tag, "TEST ACC", rep["accuracy"], "temperature", calib[tag])

json.dump(results, open(OUT / "results.json", "w"), indent=1)
json.dump(calib, open(OUT / "calib.json", "w"))
print("DONE")
