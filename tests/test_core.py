"""One runnable check: python tests/test_core.py
Fake panel finder (no panel.pt / ultralytics needed) -> crop -> real classifier -> loss maths."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import core


class FakeFinder:
    """Mimics ultralytics: one tilted 200x100 panel and one tiny speck (must be dropped by min_side)."""
    def __call__(self, img, **kw):
        big = np.float32([[100, 150], [297, 118], [314, 217], [117, 249]])
        speck = np.float32([[5, 5], [10, 5], [10, 10], [5, 10]])
        return [SimpleNamespace(masks=SimpleNamespace(xy=[big, speck]), boxes=SimpleNamespace(conf=SimpleNamespace(tolist=lambda: [0.9, 0.8])))]


img = Image.fromarray((np.random.rand(400, 500, 3) * 255).astype("uint8"))
panels = core.find_panels(img, FakeFinder())
assert len(panels) == 1 and not panels[0]["fallback"], "speck must be dropped, big panel kept"
assert panels[0]["crop"].size[0] >= 190 and panels[0]["crop"].size[1] >= 90, panels[0]["crop"].size

# no finder -> whole photo is one panel; finder that finds nothing -> none unless close-up
assert core.find_panels(img, None)[0]["fallback"]
nothing = lambda im, **kw: [SimpleNamespace(masks=None)]
assert core.find_panels(img, nothing) == [] and core.find_panels(img, nothing, closeup=True)[0]["fallback"]

model, classes, temp = core.load_model()
res = core.classify(model, classes, temp, panels, uncertain_below=0.0)
assert len(res) == 1 and res[0]["label"] in classes and 0 <= res[0]["lo"] <= res[0]["hi"] <= 100

# loss maths: area-weighted, uncertain panels excluded
fake = [dict(valid=True, lo=0, hi=0, area=300, severity="low", label="clean", review=False),
        dict(valid=True, lo=20, hi=40, area=100, severity="medium", label="dusty", review=False),
        dict(valid=False, lo=0, hi=0, area=999, severity="none", label="uncertain", review=True)]
s = core.summary(fake)
assert (s["lo"], s["hi"], s["n_ok"], s["review"], s["worst"]) == (5, 10, 2, 1, "medium"), s
assert core.loss_text(5, 10) == "5-10%" and core.loss_text(0, 0) == "0%" and core.loss_text(None, None) == "n/a"
assert core.summary([])["lo"] is None
print("ALL OK. classifier said:", res[0]["label"], f'{res[0]["conf"]:.0%}')
