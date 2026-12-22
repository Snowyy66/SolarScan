"""SolarScan core v2: panel finder (YOLO-seg) -> per-panel crop -> condition classifier -> loss range."""
import io, json
from pathlib import Path

import cv2, numpy as np, timm, torch, yaml
from PIL import Image, ImageDraw
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent.parent
SIZE = 256
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
prep = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), norm])
RULES = yaml.safe_load(open(ROOT / "src" / "rules.yaml", encoding="utf-8"))
SEV_COLOR = {"low": (46, 160, 67), "medium": (240, 170, 0), "high": (214, 40, 40), "none": (120, 120, 120)}
MODEL = ("efficientnet_b0", "efficientnet_b0")   # (weights name, timm arch): best test accuracy of the two trained
UNCERTAIN_BELOW = 0.5   # classifier confidence needed to count a panel
PANEL_CONF = 0.25       # panel finder confidence needed to accept an outline


def load_model(name=MODEL[0], arch=MODEL[1]):
    """Returns (model, classes, temperature). Temperature comes from calib.json (confidence calibration)."""
    classes = json.load(open(ROOT / "models" / "classes.json"))
    m = timm.create_model(arch, pretrained=False, num_classes=len(classes))
    m.load_state_dict(torch.load(ROOT / "models" / f"{name}.pth", map_location="cpu"))
    calib = ROOT / "models" / "calib.json"
    t = json.load(open(calib)).get(name, 1.0) if calib.exists() else 1.0
    return m.eval(), classes, t


def load_panel_finder():
    """YOLO-seg panel outliner, or None if models/panel.pt is missing (then the whole photo = one panel)."""
    p = ROOT / "models" / "panel.pt"
    if not p.exists():
        return None
    from ultralytics import YOLO
    return YOLO(str(p))


def find_panels(img, finder, conf=PANEL_CONF, closeup=False, min_side=24, max_panels=80):
    """Outline every panel and cut each out straight (perspective-corrected).
    Each panel: dict(poly Nx2 array, crop PIL, area px, det_conf, fallback bool).
    No finder, or `closeup` and nothing found -> whole photo is one panel."""
    W, H = img.size
    out = []
    if finder is not None:
        r = finder(img, conf=conf, imgsz=1280, verbose=False)[0]
        if r.masks is not None:
            arr = np.asarray(img.convert("RGB"))
            for poly, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                if len(poly) < 3:
                    continue
                poly = np.asarray(poly, dtype=np.float32)
                rect = cv2.minAreaRect(poly)
                dw, dh = int(rect[1][0]), int(rect[1][1])
                if min(dw, dh) < min_side:
                    continue
                dst = np.float32([[0, dh - 1], [0, 0], [dw - 1, 0], [dw - 1, dh - 1]])  # boxPoints order
                M = cv2.getPerspectiveTransform(cv2.boxPoints(rect).astype(np.float32), dst)
                # ponytail: crop is the rotated bounding rectangle, so a little background can leak in at the corners
                crop = Image.fromarray(cv2.warpPerspective(arr, M, (dw, dh)))
                out.append(dict(poly=poly, crop=crop, area=float(cv2.contourArea(poly)), det_conf=float(c), fallback=False))
    out.sort(key=lambda p: -p["area"])
    out = out[:max_panels]
    if not out and (finder is None or closeup):
        out = [dict(poly=np.float32([[0, 0], [W, 0], [W, H], [0, H]]), crop=img.convert("RGB"), area=float(W * H),
                    det_conf=1.0, fallback=True)]
    return out


def classify(model, classes, temp, panels, uncertain_below=UNCERTAIN_BELOW):
    if not panels:
        return []
    x = torch.stack([prep(p["crop"]) for p in panels])
    with torch.no_grad():  # original + mirrored view, then calibrated softmax
        pr = torch.softmax((model(x) + model(x.flip(3))) / 2 / temp, 1).numpy()
    out = []
    for i, (p, row) in enumerate(zip(panels, pr)):
        top, conf = int(row.argmax()), float(row.max())
        k = classes[top]
        rule = RULES["conditions"][k]
        r = {"id": i, "top": top, "label": k, "conf": conf, "lo": rule["loss_lo"], "hi": rule["loss_hi"], "valid": True,
             "severity": rule["severity"], "advice": rule["advice"], "basis": rule["basis"],
             "review": conf < RULES["review_below_confidence"], "area": p["area"], "det_conf": p["det_conf"]}
        if conf < uncertain_below:
            r.update(label="uncertain", valid=False, lo=0, hi=0, severity="none", review=True, basis="-",
                     advice="Model is not sure about this panel: check it by eye. Not counted in the loss.")
        out.append(r)
    return out


def gradcam(model, tile, class_idx):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    x = prep(tile).unsqueeze(0)
    with GradCAM(model=model, target_layers=[model.blocks[-1]]) as cam:
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(class_idx)])[0]
    rgb = np.asarray(tile.convert("RGB").resize((SIZE, SIZE)), dtype=np.float32) / 255
    return Image.fromarray(show_cam_on_image(rgb, g, use_rgb=True))


def overview(img, panels, results, width=900):
    """Photo with each panel outlined in its severity colour."""
    img = img.convert("RGB"); w0 = img.width; img.thumbnail((width, width))
    s = img.width / w0
    d = ImageDraw.Draw(img)
    for p, r in zip(panels, results):
        pts = [tuple(v) for v in (p["poly"] * s).tolist()]
        d.line(pts + [pts[0]], fill=SEV_COLOR[r["severity"]], width=3)
        d.text((pts[0][0] + 4, pts[0][1] + 4), f'{r["id"] + 1} {r["label"]} {r["conf"]:.0%}', fill=(255, 255, 255))
    return img


def summary(results):
    ok = [r for r in results if r["valid"]]
    counts = {}
    for r in results:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    tot = sum(r["area"] for r in ok)
    # loss = area-weighted average of each panel's range; the range is literature/assumption based (see rules.yaml)
    lo = sum(r["lo"] * r["area"] for r in ok) / tot if tot else None
    hi = sum(r["hi"] * r["area"] for r in ok) / tot if tot else None
    return {"counts": counts, "n_panel": len(results), "n_ok": len(ok), "lo": lo, "hi": hi,
            "loss": None if lo is None else (lo + hi) / 2, "review": sum(r["review"] for r in results),
            "worst": max((r["severity"] for r in ok), key=["low", "medium", "high"].index) if ok else "none"}


def loss_text(lo, hi):
    if lo is None:
        return "n/a"
    return f"{lo:.0f}%" if round(lo) == round(hi) else f"{lo:.0f}-{hi:.0f}%"


def gps(img):
    try:
        g = img.getexif().get_ifd(0x8825)
        if not g or 2 not in g or 4 not in g:
            return None
        deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        lat = deg(g[2]) * (-1 if g.get(1) == "S" else 1)
        lon = deg(g[4]) * (-1 if g.get(3) == "W" else 1)
        return lat, lon
    except Exception:
        return None


def make_pdf(name, img_overview, s, results, loc):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table
    buf, ss = io.BytesIO(), getSampleStyleSheet()
    png = io.BytesIO(); img_overview.save(png, "PNG"); png.seek(0)
    doc = [Paragraph("SolarScan Inspection Report", ss["Title"]), Paragraph(f"Image: {name}", ss["Normal"]),
           Paragraph(f"GPS: {loc[0]:.5f}, {loc[1]:.5f}" if loc else "GPS: not in photo", ss["Normal"]),
           Spacer(1, .3 * cm), RLImage(png, width=16 * cm, height=16 * cm * img_overview.height / img_overview.width),
           Spacer(1, .3 * cm),
           Paragraph(f"Estimated power loss: <b>{loss_text(s['lo'], s['hi'])}</b> &nbsp; Worst severity: <b>{s['worst']}</b> "
                     f"&nbsp; Panels needing human review: <b>{s['review']}</b>", ss["Normal"]), Spacer(1, .3 * cm)]
    rows = [["#", "Condition", "Conf.", "Severity", "Loss", "Advice / basis"]] + [
        [str(r["id"] + 1), r["label"] + (" *" if r["review"] else ""), f'{r["conf"]:.0%}', r["severity"],
         loss_text(r["lo"], r["hi"]), Paragraph(f'{r["advice"]} <i>({r["basis"]})</i>', ss["BodyText"])] for r in results]
    doc.append(Table(rows, colWidths=[1 * cm, 3 * cm, 1.4 * cm, 1.8 * cm, 1.8 * cm, 8 * cm],
                     style=[("GRID", (0, 0), (-1, -1), .3, "grey"), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    doc.append(Paragraph("* below confidence threshold: needs human review. Loss is an ESTIMATE range; the basis of each range "
                         "(cited or assumed) is shown per panel.", ss["Italic"]))
    SimpleDocTemplate(buf, pagesize=A4).build(doc)
    return buf.getvalue()
