"""Runs ON Kaggle (GPU, Internet ON). Trains a small YOLO11n-seg that outlines solar PANELS (one class).
Needs a free Roboflow API key in Kaggle: Add-ons > Secrets > name ROBOFLOW_API_KEY.
Output: /kaggle/working/panel.pt (~6 MB). Put it in solarscan/models/."""
import os, random, shutil, subprocess, sys, threading, types
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "roboflow"], check=True)
from roboflow import Roboflow
from ultralytics import YOLO

try:
    from kaggle_secrets import UserSecretsClient
    KEY = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")
except Exception:
    KEY = os.environ["ROBOFLOW_API_KEY"]

# (workspace, project) from the universe.roboflow.com URL. All CC BY 4.0 or similar: CHECK the licence on each page.
# Tried and failed on Kaggle (add back only if fixed): marguerite/vienna-... (no access), thesis-nns8j/solar-panels-instance-segmentation
# (no version), certgenerator/solar-panel-segmentation-g3rv5 (no version), nust-seecs/solarpanel-segmentation-for-isla (hangs).
DATASETS = [("eqtl", "segmentation-solar-panel")]
print("train_panel.py v4 (eqtl only, 15 min download timeout, reuses downloaded data)")
OUT, MERGED = Path("/kaggle/working"), Path("/kaggle/working/panels")
shutil.rmtree(MERGED, ignore_errors=True)  # a re-run in the same session must not pile up old copies
CAP = {"train": 1500, "valid": 150, "test": 150}  # max images taken per dataset and split
rf = Roboflow(api_key=KEY)

n_ok = 0
for k, (ws, proj) in enumerate(DATASETS):
    box = []  # download runs in a thread: Roboflow can hang forever on "Generating version", so give up after 15 min (Roboflow speed varies a lot: 1 to 4 min seen)

    def fetch():
        try:
            if (Path(f"/kaggle/working/raw{k}") / "train" / "images").exists():  # already downloaded in this session: reuse
                box.append(types.SimpleNamespace(location=f"/kaggle/working/raw{k}")); return
            project = rf.workspace(ws).project(proj)
            ver = max(int(v.version) for v in project.versions())
            box.append(project.version(ver).download("yolov8", location=f"/kaggle/working/raw{k}"))
        except Exception as e:  # one broken dataset must not kill the run
            box.append(e)
    t = threading.Thread(target=fetch, daemon=True); t.start(); t.join(900)
    if t.is_alive() or not box or isinstance(box[0], Exception):
        print(f"SKIP {ws}/{proj}: {'timeout' if t.is_alive() else box[0] if box else 'no result'}")
        continue
    ds = box[0]
    n_ok += 1
    for split in ("train", "valid", "test"):
        imgs, lbls = Path(ds.location) / split / "images", Path(ds.location) / split / "labels"
        if not imgs.exists():
            continue
        out = "valid" if split == "test" else split   # fold test into valid; real test = your own photos
        (MERGED / out / "images").mkdir(parents=True, exist_ok=True)
        (MERGED / out / "labels").mkdir(parents=True, exist_ok=True)
        ims = sorted(imgs.iterdir()); random.Random(0).shuffle(ims)  # a big dataset must not drown the others / the time limit
        for im in ims[:CAP[split]]:
            lb = lbls / (im.stem + ".txt")
            if not lb.exists():
                continue
            # every dataset has its own class ids/names: force everything to class 0 = "panel"
            rows = [" ".join(["0"] + r.split()[1:]) for r in lb.read_text().splitlines() if r.strip()]
            shutil.copy(im, MERGED / out / "images" / f"{k}_{im.name}")
            (MERGED / out / "labels" / f"{k}_{im.stem}.txt").write_text("\n".join(rows))
assert n_ok, "no dataset downloaded: check the API key / dataset names"
print("datasets used:", n_ok)

(OUT / "panels.yaml").write_text(f"path: {MERGED}\ntrain: train/images\nval: valid/images\nnames:\n  0: panel\n")
model = YOLO("yolo11n-seg.pt")
model.train(data=str(OUT / "panels.yaml"), epochs=30, imgsz=640, batch=16, project=str(OUT / "runs"), name="panel", exist_ok=True)
shutil.copy(model.trainer.best, OUT / "panel.pt")  # save the file FIRST; the metrics print below must not be able to lose it
print("panel.pt saved")
m = model.val()
print("MASK mAP50:", m.seg.map50, "mAP50-95:", m.seg.map)
print("DONE: download panel.pt")
