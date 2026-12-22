import io, sys
from html import escape
from pathlib import Path

import folium, pandas as pd, streamlit as st
from PIL import Image, ImageOps
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).parent / "src"))
import core, viz

st.set_page_config("SolarScan", "☀️", layout="wide", initial_sidebar_state="collapsed")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#f6f8fc;--card:#fff;--line:#e5eaf3;--ink:#1f2a44;--muted:#66728c;--brand:#f97316;--brand2:#f59e0b;--blue:#2563eb;
--low:#16a34a;--medium:#d97706;--high:#dc2626;--none:#7b8498}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,sans-serif;color:var(--ink)}
.stApp{background:radial-gradient(1200px 500px at 85% -10%,#fff3df 0%,transparent 60%),radial-gradient(900px 500px at -10% 0%,#e6f0ff 0%,transparent 55%),var(--bg)}
header[data-testid="stHeader"],#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.block-container{max-width:1120px;padding:1rem 1.2rem 3rem}
/* navbar */
.nav{display:flex;align-items:center;justify-content:space-between;padding:.7rem 1.1rem;background:rgba(255,255,255,.85);
 backdrop-filter:blur(8px);border:1px solid var(--line);border-radius:16px;margin-bottom:1.2rem;box-shadow:0 4px 18px rgba(31,42,68,.05)}
.brand{display:flex;align-items:center;gap:.6rem;font-weight:800;font-size:1.25rem;letter-spacing:-.02em}
.logo{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;font-size:1.1rem;
 background:linear-gradient(135deg,var(--brand2),var(--brand));box-shadow:0 4px 12px rgba(249,115,22,.35)}
.nav small{color:var(--muted);font-weight:500}
/* stepper */
.steps{display:flex;gap:.6rem;align-items:center;justify-content:center;margin:.2rem 0 1.4rem;flex-wrap:wrap}
.step{display:flex;align-items:center;gap:.5rem;padding:.45rem .9rem;border-radius:99px;background:#fff;border:1px solid var(--line);
 color:var(--muted);font-weight:600;font-size:.9rem}
.step b{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;font-size:.8rem;background:#eef2f9;color:var(--muted)}
.step.on{color:var(--ink);border-color:#fdba74;box-shadow:0 4px 14px rgba(249,115,22,.15)}
.step.on b{background:linear-gradient(135deg,var(--brand2),var(--brand));color:#fff}
.step.done b{background:var(--low);color:#fff}.step.done{color:var(--ink)}
.bar{width:28px;height:2px;background:var(--line)}
/* hero */
.hero{display:grid;grid-template-columns:1.25fr 1fr;gap:1rem;align-items:center;padding:2rem 2.2rem;border-radius:24px;
 background:linear-gradient(135deg,#fff8ea 0%,#eef5ff 100%);border:1px solid var(--line);box-shadow:0 10px 34px rgba(31,42,68,.07)}
.hero h1{margin:0 0 .5rem;padding:0;font-size:2.35rem;line-height:1.15;letter-spacing:-.03em;font-weight:800;color:var(--ink)!important;background:none!important}
.hero h1 .grad{display:inline-block;background:linear-gradient(90deg,var(--brand),var(--blue));-webkit-background-clip:text;background-clip:text;color:transparent;-webkit-text-fill-color:transparent}
.hero p{margin:0;color:var(--muted);font-size:1.02rem;line-height:1.55}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:1rem}
.chip{padding:.28rem .7rem;border-radius:99px;font-size:.8rem;font-weight:600;background:#fff;border:1px solid var(--line)}
@media(max-width:800px){.hero{grid-template-columns:1fr}.hero svg{display:none}}
/* cards (st.container(key="card...")) */
[class*="st-key-card"]{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:1.3rem 1.4rem;
 box-shadow:0 8px 28px rgba(31,42,68,.06);margin-top:1rem}
.h2{font-size:1.25rem;font-weight:700;margin:0 0 .25rem;letter-spacing:-.01em}.sub{color:var(--muted);font-size:.93rem;margin:0 0 .8rem}
/* kpi */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin:.2rem 0 1rem}
@media(max-width:800px){.kpis{grid-template-columns:repeat(2,1fr)}}
.kpi{background:#fff;border:1px solid var(--line);border-radius:16px;padding:.9rem 1rem;box-shadow:0 4px 16px rgba(31,42,68,.04)}
.kpi .l{color:var(--muted);font-size:.78rem;font-weight:600;text-transform:uppercase;letter-spacing:.05em}
.kpi .v{font-size:1.9rem;font-weight:800;letter-spacing:-.03em;margin-top:.15rem}
.kpi.big{background:linear-gradient(135deg,#fff4e0,#ffe9d2);border-color:#fdba74}
.badge{display:inline-block;padding:.2rem .75rem;border-radius:99px;color:#fff;font-weight:700;font-size:.8rem;letter-spacing:.03em}
/* widgets */
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{border-radius:12px;font-weight:700;padding:.6rem 1.2rem;border:1px solid var(--line)}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{
 background:linear-gradient(135deg,var(--brand2),var(--brand));border:none;color:#fff;box-shadow:0 6px 16px rgba(249,115,22,.3)}
.stButton>button[kind="primary"]:hover{filter:brightness(1.05);transform:translateY(-1px)}
[data-testid="stFileUploaderDropzone"]{border:2px dashed #fdba74;border-radius:18px;background:#fffaf3;padding:1.6rem}
.stTabs [data-baseweb="tab"]{font-weight:600}
[data-testid="stImage"] img{border-radius:14px}
.foot{text-align:center;color:var(--muted);font-size:.82rem;margin-top:2rem}
</style>"""
st.markdown(CSS + viz.CSS, unsafe_allow_html=True)

PANEL_SVG = """<svg viewBox="0 0 320 220" width="100%" style="max-height:210px"><defs>
<linearGradient id="g" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#3b82f6"/><stop offset="1" stop-color="#1e40af"/></linearGradient></defs>
<circle cx="262" cy="52" r="30" fill="#fbbf24"/><g stroke="#fbbf24" stroke-width="5" stroke-linecap="round">
<path d="M262 6v10M262 88v10M216 52h10M298 52h10M229 19l7 7M288 78l7 7M295 19l-7 7M236 78l-7 7"/></g>
<g transform="skewX(-14) translate(40 0)"><rect x="30" y="92" width="210" height="100" rx="8" fill="url(#g)" stroke="#fff" stroke-width="4"/>
<g stroke="#93c5fd" stroke-width="2" opacity=".85"><path d="M100 92v100M170 92v100M30 125h210M30 158h210"/></g></g>
<path d="M90 196l-14 22M210 196l14 22" stroke="#94a3b8" stroke-width="5" stroke-linecap="round"/></svg>"""

SEV = {"low": "#16a34a", "medium": "#d97706", "high": "#dc2626", "none": "#7b8498"}
CONDS = [("✨", "Clean"), ("🌫️", "Dusty"), ("🐦", "Bird droppings"), ("❄️", "Snow"), ("⚡", "Electrical damage"), ("💥", "Physical damage")]
DEFAULTS = {"unc": 50, "pan": 25, "closeup": False}
for k, v in {"step": 1, "saved": [], "cfg": dict(DEFAULTS), "out": None}.items():
    st.session_state.setdefault(k, v)
S = st.session_state


def badge(sev):
    return f'<span class="badge" style="background:{SEV[sev]}">{sev.upper()}</span>'


def go(step):
    S["step"] = step


def new_photos():
    S.update(step=1, saved=[], out=None)


@st.cache_resource(show_spinner="Loading AI models (first time only)...")
def load_all():
    model, classes, temp = core.load_model()
    return model, classes, temp, core.load_panel_finder()


model, classes, temp, finder = load_all()

# ---------- navbar + stepper ----------
st.markdown('<div class="nav"><div class="brand"><div class="logo">☀️</div>SolarScan</div>'
            '<small>AI solar panel inspection</small></div>', unsafe_allow_html=True)
labels = ["Upload", "Settings", "Results"]
html = ""
for i, t in enumerate(labels, 1):
    cls = "on" if i == S["step"] else "done" if i < S["step"] else ""
    html += f'<div class="step {cls}"><b>{"✓" if i < S["step"] else i}</b>{t}</div>' + ('<div class="bar"></div>' if i < 3 else "")
st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)

if finder is None:
    st.warning("Panel finder (models/panel.pt) not found: each photo is treated as ONE panel (close-up mode). "
               "Walls, roof and sky will NOT be ignored.")

# =============== STEP 1: upload ===============
if S["step"] == 1:
    chips = "".join(f'<span class="chip">{e} {n}</span>' for e, n in CONDS)
    st.markdown(f"""<div class="hero"><div><h1>Find solar panel problems <span class="grad">from a single photo</span></h1>
<p>Upload drone or rooftop photos. SolarScan finds each panel, checks its condition and estimates the power you are losing.</p>
<div class="chips">{chips}</div></div>{PANEL_SVG}</div>""", unsafe_allow_html=True)
    with st.container(key="card_upload"):
        st.markdown('<div class="h2">① Upload your photos</div><div class="sub">JPG or PNG. Several photos at once are fine. Nothing runs until you press Analyze.</div>', unsafe_allow_html=True)
        files = st.file_uploader("Photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True, label_visibility="collapsed")
        if files:
            cols = st.columns(min(len(files), 6))
            for c, f in zip(cols, files):
                c.image(f, caption=f.name[:18], width="stretch")
        if st.button("Next: settings →", type="primary", disabled=not files):
            S["saved"] = [(f.name, f.getvalue()) for f in files]  # keep bytes: the uploader disappears on the next step
            S["out"] = None
            go(2); st.rerun()

# =============== STEP 2: settings ===============
elif S["step"] == 2:
    with st.container(key="card_settings"):
        st.markdown(f'<div class="h2">② Settings</div><div class="sub">{len(S["saved"])} photo(s) ready. The defaults work for most photos.</div>', unsafe_allow_html=True)
        with st.form("settings"):
            c1, c2 = st.columns(2)
            pan = c1.slider("Panel finder strictness (%)", 5, 90, S["cfg"]["pan"],
                            help="Lower = finds more panels (maybe some false ones). Higher = stricter.")
            unc = c2.slider("Ignore a panel if the condition model is less sure than (%)", 20, 90, S["cfg"]["unc"],
                            help="Unsure panels are greyed out and not counted in the power loss.")
            closeup = st.checkbox("This is a close-up of one panel (if no panel is found, use the whole photo)", S["cfg"]["closeup"])
            b1, b2, b3 = st.columns([1, 1, 2])
            back = b1.form_submit_button("← Back")
            reset = b2.form_submit_button("↺ Defaults")
            run = b3.form_submit_button("▶ Analyze photos", type="primary", width="stretch")
        if back:
            go(1); st.rerun()
        if reset:
            S["cfg"] = dict(DEFAULTS); st.rerun()
        if run:
            S["cfg"] = {"pan": pan, "unc": unc, "closeup": closeup}
            S["out"] = None
            go(3); st.rerun()

# =============== STEP 3: results ===============
else:
    if S["out"] is None:
        out, bar = [], st.progress(0.0, "Starting...")
        cfg = S["cfg"]
        for i, (name, data) in enumerate(S["saved"]):
            bar.progress(i / len(S["saved"]), f"Analyzing {name} ({i + 1}/{len(S['saved'])})...")
            raw = Image.open(io.BytesIO(data))
            loc = core.gps(raw)
            img = ImageOps.exif_transpose(raw).convert("RGB")
            img.thumbnail((2200, 2200))
            panels = core.find_panels(img, finder, cfg["pan"] / 100, cfg["closeup"])
            res = core.classify(model, classes, temp, panels, cfg["unc"] / 100)
            out.append(dict(name=name, loc=loc, panels=panels, res=res, s=core.summary(res), ov=core.overview(img, panels, res)))
        bar.empty()
        S["out"] = out
    out = S["out"]

    top = st.columns([3, 1])
    top[0].markdown('<div class="h2" style="margin-top:.3rem">③ Results</div>', unsafe_allow_html=True)
    top[1].button("＋ New photos", on_click=new_photos, width="stretch")
    st.button("← Change settings", on_click=go, args=(2,))

    if len(out) > 1:
        with st.container(key="card_all"):
            st.markdown('<div class="h2">All photos</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{"Photo": o["name"], "Est. power loss": core.loss_text(o["s"]["lo"], o["s"]["hi"]),
                                        "Worst severity": o["s"]["worst"], "Panels counted": f"{o['s']['n_ok']}/{o['s']['n_panel']}",
                                        "Needs review": o["s"]["review"]} for o in out]), hide_index=True, width="stretch")

    def cards(rs, panels, per_row=4):
        for i in range(0, len(rs), per_row):
            for col, r in zip(st.columns(per_row), rs[i:i + per_row]):
                col.image(panels[r["id"]]["crop"], width="stretch")
                col.markdown(viz.panel_card(r), unsafe_allow_html=True)

    pins = []
    for n, o in enumerate(out):
        s, res, panels = o["s"], o["res"], o["panels"]
        st.markdown(f'<div class="h2" style="margin:1.6rem 0 .6rem">📷 {escape(o["name"])}</div>', unsafe_allow_html=True)
        if not res:
            st.error("No solar panel found in this photo. If it is a close-up of one panel, go back to Settings and tick the close-up option.")
            continue
        st.markdown(viz.hero(s, res), unsafe_allow_html=True)
        a, b = st.columns(2)
        with a.container(key=f"card_health{n}"):
            st.markdown('<div class="vz-h">How healthy are the panels?</div><div class="vz-sub">Each block is a group of panels.</div>'
                        + viz.health_bar(res) + '<div class="vz-h" style="margin-top:1.1rem">What did we find?</div>'
                        + viz.condition_bars(res), unsafe_allow_html=True)
        with b.container(key=f"card_photo{n}"):
            st.markdown('<div class="vz-h">Where are the problems?</div><div class="vz-sub">The numbers match the panel cards below. '
                        'Outline: green = fine, amber = clean it, red = repair, grey = not sure.</div>', unsafe_allow_html=True)
            st.image(o["ov"], width="stretch")
        with b.container(key=f"card_todo{n}"):
            st.markdown('<div class="vz-h">What should I do?</div><div class="vz-sub">Most urgent first.</div>' + viz.actions(res),
                        unsafe_allow_html=True)
        with st.container(key=f"card_panels{n}"):
            ranked = sorted(res, key=lambda r: (not r["valid"], -r["hi"], r["id"]))
            st.markdown(f'<div class="vz-h">Your panels, worst first</div><div class="vz-sub">{len(res)} panel(s) found. '
                        'Health 100 = nothing is wasted.</div>', unsafe_allow_html=True)
            cards(ranked[:8], panels)
            if len(ranked) > 8:
                with st.expander(f"Show the other {len(ranked) - 8} panels"):
                    cards(ranked[8:], panels)
        with st.expander("📋 See everything as a table"):
            st.dataframe(pd.DataFrame([{"Panel": r["id"] + 1, "What we found": viz.COND.get(r["label"], viz.COND["uncertain"])[1],
                                        "How sure": f"{r['conf']:.0%}", "Power wasted": viz.loss_text(r["lo"], r["hi"]) + "%" if r["valid"] else "not counted",
                                        "What to do": r["advice"]} for r in res]), hide_index=True, width="stretch")
        with st.expander("🔬 More details (heatmap, how the loss was chosen) and PDF report"):
            valid = [i for i, r in enumerate(res) if r["valid"]]
            default = max(valid, key=lambda i: res[i]["hi"]) if valid else 0
            k = st.selectbox("Choose a panel", range(len(res)), index=default, key=f"panel{n}",
                             format_func=lambda i: f"Panel {i + 1}: {res[i]['label']} ({res[i]['conf']:.0%})")
            r = res[k]
            c1, c2 = st.columns(2)
            c1.image(panels[k]["crop"], caption="Panel (cut out and straightened)", width="stretch")
            c2.image(core.gradcam(model, panels[k]["crop"], r["top"]), caption="Heatmap: red/yellow = where the AI looked", width="stretch")
            st.caption(f"How the loss was chosen: {r['basis']}")
            st.download_button("📄 Download PDF report", core.make_pdf(o["name"], o["ov"], s, res, o["loc"]),
                               f"{Path(o['name']).stem}_report.pdf", "application/pdf", key=f"pdf{n}", type="primary")
        if o["loc"] and res:
            pins.append((o["name"], o["loc"], s))

    if pins:
        with st.container(key="card_map"):
            st.markdown('<div class="h2">🗺️ Photo locations</div><div class="sub">From the GPS data inside the photos.</div>', unsafe_allow_html=True)
            mp = folium.Map(location=pins[0][1], zoom_start=17)
            for nm, ll, s in pins:
                folium.Marker(ll, popup=f"{nm}: {core.loss_text(s['lo'], s['hi'])} loss, {s['worst']}").add_to(mp)
            st_folium(mp, height=350, width="stretch")

st.markdown('<div class="foot">College project · a screening aid, not a diagnosis · loss values are estimates</div>', unsafe_allow_html=True)
