# ☀️ SolarScan

Upload photos of solar panels. SolarScan **finds each panel**, tells you its **condition** (clean, dusty, bird droppings, snow, electrical damage, cracked/broken), and **estimates how much power is being wasted**. Results are shown as a simple dashboard that anyone can read, and as a PDF report.

> College project. The AI is trained on public internet images, so treat it as a **screening aid, not a diagnosis**. The power-loss numbers are **estimates** (see [Power loss](#power-loss-how-the-estimate-works)).

---

## The two versions

### Version 1 (the first approach, branch `main`)
How it worked:
1. Cut every photo into a grid of squares (3×3 by default).
2. Ask a general AI model (CLIP): "is this square a solar panel?" to ignore sky and roof.
3. Three image classifiers (MobileNetV3, EfficientNet-B0, EfficientNet-B2) voted on the condition of each square.
4. Power loss was a **fixed guess per class** (for example "dusty = 15%" every time).
5. A basic Streamlit page showed the result.

What was wrong with it:
- **Squares are not panels.** A square could be half panel, half wall, so walls and roofs got analysed too.
- **Dust is not "yes or no".** Clean vs dusty was the biggest confusion (about 25 of 192 test images swapped).
- **The loss numbers were guesses**, the same for every panel whatever its size.
- **The test score was a bit too friendly.** Only exact duplicate images were removed, so near-identical web images could sit in both the training and test set.
- **Heavy.** CLIP is a 600 MB download and three models run on every square.

Test accuracy of version 1 (192 test images): MobileNetV3 76%, EfficientNet-B0 77%, EfficientNet-B2 73%.

### Version 2 (this branch, `v2-panel-detect`)
What we changed and why:

| Problem in v1 | What v2 does |
|---|---|
| Grid squares include walls and roofs | A small **panel finder** (YOLO11n-seg) draws an outline around each real panel. Only the inside of the outline is analysed. |
| Panels are tilted in photos | Each panel is cut out and **straightened** before it is classified. |
| 600 MB CLIP and 3 models | CLIP removed. **One** model (EfficientNet-B0). The app is much lighter and needs no GPU. |
| Overconfident or unsure answers | Confidence is **calibrated** (temperature scaling), so "not sure" really means not sure. Unsure panels are left out of the total. |
| Test set leaked | Near-duplicate images are **grouped and kept on one side** of the split. The test score is now more honest. |
| Fixed loss guess | Loss is a **range per condition**, weighted by panel size, and every range says whether it is **cited** or **assumed**. |
| Basic page | A **step-by-step web-style app** (Upload, Settings, Results) with a **dashboard**: big loss number, traffic-light status, health bar, "what should I do", and one card per panel. |

Test accuracy of version 2 (183 test images, stricter split): **EfficientNet-B0 82.0%**, MobileNetV3 78.1%. The two scores are not directly comparable, because the split is different.

## How it works (v2)

```
Photo → [1] Panel finder (YOLO11n-seg) → outline of every panel
      → [2] Cut out + straighten each panel
      → [3] Condition model (EfficientNet-B0) → one of 6 conditions + confidence
      → [4] Power-loss range (src/rules.yaml), weighted by panel size
      → Dashboard + PDF report
```

The six conditions: `clean`, `dusty`, `bird_drop`, `snow_covered`, `electrical_damage`, `physical_damage`.

If the panel finder is missing, or you tick **"close-up of one panel"**, the whole photo is treated as one panel.

## Results (honest numbers)

| Part | Score | Notes |
|---|---|---|
| Condition model, EfficientNet-B0 | **82.0%** accuracy, 183 test images | Weak spots: `physical_damage` F1 0.53 (only 7 test images, so this number jumps around) and `dusty` recall 67% (some dusty panels are called clean). Best classes: `snow_covered`, `clean`, `electrical_damage`. |
| Condition model, MobileNetV3 | 78.1% | Smaller alternative. |
| Panel finder | mask mAP50 **0.76**, box mAP50 0.82 | Measured on 300 images from one public dataset of **aerial (top-down)** photos. |

Full per-class scores and confusion matrices are in `models/results.json`.

## Limitations (please read)
- **The panel finder was trained only on aerial, top-down photos** (one public dataset). It has **not been tested on real side-view or close rooftop photos**, where it may be weaker.
- **Domain gap for the condition model:** it learned from web photos of single panels, so real drone photos are harder.
- **Small data:** about 900 unique damage images, so scores can move a few points either way. `physical_damage` and `electrical_damage` have the fewest images.
- **Dust is still a label** (clean or dusty), not a measured percentage.
- **Loss numbers are estimates.** Some are only assumptions (see below). There is no real power-meter data behind them.
- Hot spots need **thermal images**, which this project does not use.

## Power loss: how the estimate works

Each condition has a loss **range** in [`src/rules.yaml`](src/rules.yaml). The photo's loss is the **average of the panels, weighted by panel size**. Unsure panels are left out.

| Condition | Loss range | Basis |
|---|---|---|
| clean | 0% | no defect |
| dusty | 5–25% | cited: dirt can cut output by up to about 50%; the typical range is our own choice |
| bird_drop | 10–35% | **assumed**: one shaded cell limits its whole bypass-diode string (about 1/3 of a 60-cell panel). No measured data found. |
| snow_covered | 60–100% | **assumed**: output falls roughly with the covered area |
| electrical_damage | 30–70% | **assumed**: a failed diode or string switches off about 1/3 or more of the panel |
| physical_damage | 5–40% | cited: cell cracks usually cost 1–15%; broken glass is higher, upper limit assumed |

Edit the numbers in `rules.yaml`, no code change needed. For the thesis, replace the "assumed" rows with cited papers or your own measurements.

## Run it on your computer

### Easy way (Windows)
1. Install **Python 3.10 or newer** from python.org (tick **"Add Python to PATH"**).
2. Download or clone this repo, then switch to this branch: `git checkout v2-panel-detect`.
3. **Double-click `run.bat`.** The first run installs everything (a few minutes, a large download). Later runs start straight away.
4. Your browser opens the app. Upload photos, press **Analyze**.

### Manual way (Windows / Mac / Linux)
```bash
git clone https://github.com/SagarGidwani1/solar-panel-detect.git
cd solar-panel-detect
git checkout v2-panel-detect
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
No GPU is needed. The trained models (about 40 MB) are in `models/`.

Check the code works: `python tests/test_core.py`

## Using the app
| Step | What to do |
|---|---|
| ① Upload | Add photos (jpg/png). Nothing runs yet. |
| ② Settings | How strict the panel finder is, how unsure a panel may be before it is ignored, and the close-up option. **Defaults** puts everything back. |
| ③ Results | Dashboard per photo, panel cards, a table view, heatmaps, GPS map and a PDF report. |

## Project structure
```
app.py                    the web app (Streamlit): upload, settings, results
src/core.py               panel finder, straightening, condition model, loss, GPS, PDF
src/viz.py                the dashboard pieces (HTML/CSS charts)
src/rules.yaml            advice and loss range per condition (edit this, no code change)
models/                   efficientnet_b0.pth, mobilenetv3.pth, panel.pt, classes.json, calib.json, results.json
kaggle/train_classifier.py  trains the condition model (Kaggle free GPU)
kaggle/train_panel.py       trains the panel finder (Kaggle free GPU)
kaggle/train.py             old v1 training script (kept for reference)
tests/test_core.py        quick self-check
.streamlit/config.toml    light theme
run.bat                   one-click setup + launch (Windows)
```

## How the models were trained
Both run on **Kaggle's free GPU**, not on your laptop.

**Condition model** (about 40 minutes)
1. New Kaggle notebook, turn on **GPU**.
2. Add the two datasets below as inputs.
3. Paste [`kaggle/train_classifier.py`](kaggle/train_classifier.py) and run it.
4. Download `efficientnet_b0.pth`, `mobilenetv3.pth`, `classes.json`, `calib.json`, `results.json` into `models/`.

**Panel finder** (about 20 minutes)
1. New Kaggle notebook, turn on **GPU** and **Internet**.
2. Make a free Roboflow account and copy your API key.
3. In Kaggle: Add-ons > Secrets > add `ROBOFLOW_API_KEY`. **Never put the key in the code or commit it.**
4. Paste [`kaggle/train_panel.py`](kaggle/train_panel.py) and run it.
5. Download `panel.pt` into `models/`.

**Data** (public; check each licence before reusing)
- [PV Panel Defect Dataset](https://www.kaggle.com/datasets/alicjalena/pv-panel-defect-dataset), 6 classes, CC BY-NC-SA 4.0.
- [Solar Panel dust detection](https://www.kaggle.com/datasets/hemanthsai7/solar-panel-dust-detection), clean vs dusty, CC0.
- [Segmentation Solar Panel (Roboflow Universe, Antwerp)](https://universe.roboflow.com/eqtl/segmentation-solar-panel), panel outlines from aerial photos. Check its licence on that page.

Clean and dusty are capped at 700 images each so the damage classes are not drowned out.

## Ideas for next steps
- Test the panel finder on real rooftop and drone photos, and add that kind of data (the biggest win).
- Measure dust as a percentage (for example with the DeepSolarEye dataset) instead of clean/dusty.
- Replace the "assumed" loss ranges with cited papers or real power readings.
- Add thermal images for hot spots.

## Credits and licences
Datasets by their authors (links above). Models and tools: [timm](https://github.com/huggingface/pytorch-image-models), [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0, fine for a college project, check it before any commercial use), [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam). Built with Streamlit, Folium and ReportLab.
