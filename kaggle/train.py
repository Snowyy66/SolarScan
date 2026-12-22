"""Runs ON Kaggle (GPU). Trains EfficientNet-B0 and MobileNetV3 on the attached dataset,
saves weights + metrics to /kaggle/working. No local setup needed."""
import hashlib, json, random
from pathlib import Path
import numpy as np, timm, torch, torch.nn as nn
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # scraped images are sometimes cut off; don't crash on them
Image.MAX_IMAGE_PIXELS = None
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

OUT = Path("/kaggle/working")
EXT = {".jpg", ".jpeg", ".png"}
EPOCHS, BS, SIZE = 20, 32, 256
dev = "cuda"
random.seed(42); torch.manual_seed(42)

# ---- data: dedupe, label = parent folder name, stratified 80/10/10 ----
seen, by_cls = set(), {}
for p in sorted(Path("/kaggle/input").rglob("*")):
    if p.suffix.lower() not in EXT:
        continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen:
        continue
    seen.add(h)
    c = p.parent.name.lower().replace(" ", "_").replace("-", "_")
    by_cls.setdefault(c, []).append(str(p))
print("RAW COUNTS:", {c: len(v) for c, v in by_cls.items()})
CAP = 700  # clean/dusty come from a 2,500-image set; cap so the damage classes aren't drowned out
for c in by_cls:
    random.shuffle(by_cls[c]); by_cls[c] = by_cls[c][:CAP]
classes = sorted(by_cls)
print("CLASS COUNTS:", {c: len(v) for c, v in by_cls.items()})
split = {"train": [], "val": [], "test": []}
for ci, c in enumerate(classes):
    f = by_cls[c]; random.shuffle(f); n = len(f)
    split["train"] += [(x, ci) for x in f[: int(.8 * n)]]
    split["val"] += [(x, ci) for x in f[int(.8 * n): int(.9 * n)]]
    split["test"] += [(x, ci) for x in f[int(.9 * n):]]
json.dump(classes, open(OUT / "classes.json", "w"))
json.dump(split, open(OUT / "split.json", "w"))

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.6, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.ColorJitter(0.3, 0.3, 0.3), T.RandomApply([T.GaussianBlur(5)], 0.3), T.ToTensor(), norm])
tf_eval = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), norm])


class DS(Dataset):
    def __init__(s, items, tf): s.items, s.tf = items, tf
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        p, y = s.items[i]
        im = Image.open(p); im.draft("RGB", (SIZE * 2, SIZE * 2))  # fast JPEG downscale for huge photos
        return s.tf(im.convert("RGB")), y


def loader(name, tf, shuffle):
    return DataLoader(DS(split[name], tf), BS, shuffle=shuffle, num_workers=4)


dl_tr, dl_va, dl_te = loader("train", tf_train, True), loader("val", tf_eval, False), loader("test", tf_eval, False)
cnt = np.bincount([y for _, y in split["train"]], minlength=len(classes))
weights = torch.tensor(cnt.sum() / (len(classes) * np.maximum(cnt, 1)), dtype=torch.float).to(dev)


def predict(m, dl):
    m.eval(); ys, ps = [], []
    with torch.no_grad(), torch.autocast("cuda"):
        for x, y in dl:
            ps += m(x.to(dev)).argmax(1).cpu().tolist(); ys += y.tolist()
    return ys, ps


results = {}
for tag, arch in [("mobilenetv3", "mobilenetv3_large_100"), ("efficientnet_b0", "efficientnet_b0"), ("efficientnet_b2", "efficientnet_b2")]:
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
        ys, ps = predict(m, dl_va)
        acc = float(np.mean(np.array(ys) == np.array(ps)))
        print(f"{tag} epoch {ep + 1}/{EPOCHS} val_acc={acc:.4f}", flush=True)
        if acc >= best:
            best = acc; torch.save(m.state_dict(), OUT / f"{tag}.pth")
    m.load_state_dict(torch.load(OUT / f"{tag}.pth"))
    ys, ps = predict(m, dl_te)
    rep = classification_report(ys, ps, target_names=classes, output_dict=True, zero_division=0)
    results[tag] = {"best_val_acc": best, "test_acc": rep["accuracy"], "report": rep,
                    "confusion_matrix": confusion_matrix(ys, ps).tolist()}
    print(tag, "TEST ACC", rep["accuracy"])

json.dump(results, open(OUT / "results.json", "w"), indent=1)
print("DONE")
