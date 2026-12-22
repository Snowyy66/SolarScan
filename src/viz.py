"""Dashboard pieces as plain HTML/CSS (no chart library). Written for a reader who knows nothing about solar panels.
Colour rules: status colours (good/warning/critical) only mean a state and always come with an icon + label;
the condition bars are ONE hue (they compare counts); marks are thin, 2px gaps between segments, no borders."""
from html import escape

GOOD, WARN, CRIT, MUTED, BLUE = "#0ca30c", "#fab219", "#d03b3b", "#898781", "#2a78d6"
LEVELS = {  # level -> (colour, text on that colour, icon, label)
    "good": (GOOD, "#fff", "✓", "Healthy"), "warn": (WARN, "#0b0b0b", "!", "Needs cleaning"),
    "crit": (CRIT, "#fff", "✕", "Needs repair"), "none": (MUTED, "#fff", "?", "Not sure")}
# condition -> (icon, plain name, one-line meaning, group)
COND = {"clean": ("✨", "Clean", "Working well", "good"),
        "dusty": ("💨", "Dusty", "Dust blocks some sunlight", "warn"),
        "bird_drop": ("🐦", "Bird droppings", "Dirty spots shade the cells", "warn"),
        "snow_covered": ("❄️", "Snow covered", "Snow blocks the sun", "warn"),
        "electrical_damage": ("⚡", "Electrical fault", "Wiring or a diode is not working", "crit"),
        "physical_damage": ("💥", "Cracked or broken", "The glass or a cell is cracked", "crit"),
        "uncertain": ("❓", "Not sure", "The AI could not decide: check by eye", "none")}
ACTION = {"high": ("crit", "✕", "Fix now"), "medium": ("warn", "!", "Clean soon"), "low": ("good", "✓", "All good")}


def loss_text(lo, hi):
    if lo is None:
        return "n/a"
    return f"{lo:.0f}" if round(lo) == round(hi) else f"{lo:.0f}–{hi:.0f}"


def group(r):
    return COND.get(r["label"], COND["uncertain"])[3]


def verdict(s, res):
    """(level, headline, plain sentence) for the whole photo, from the worst thing found."""
    if s["lo"] is None:
        return "none", "We could not decide", "The AI was not sure about any panel. Please look at them by eye."
    n = {k: sum(1 for r in res if r["valid"] and group(r) == k) for k in ("good", "warn", "crit")}
    if n["crit"]:
        return "crit", "Some panels are damaged", f"{n['crit']} of {s['n_ok']} panels look broken or faulty. Ask a technician to check them soon."
    if n["warn"]:
        return "warn", "Your panels need cleaning", f"{n['warn']} of {s['n_ok']} panels are dirty or covered. Cleaning them is the easy fix."
    return "good", "Your panels look healthy", f"All {s['n_ok']} checked panels look clean. No action needed."


def health(r):
    """0-100 score for one panel (100 = nothing is lost); None if the AI was not sure."""
    return round(100 - (r["lo"] + r["hi"]) / 2) if r["valid"] else None


def hero(s, res):
    lvl, title, text = verdict(s, res)
    c, tc, ic, lab = LEVELS[lvl]
    lo, hi = s["lo"], s["hi"]
    meter = ""
    if lo is not None:
        meter = (f'<div class="vz-track" style="--c:{c}" role="img" aria-label="Estimated power loss {loss_text(lo, hi)} percent" '
                 f'title="Estimated power loss: {loss_text(lo, hi)}%">'
                 f'<i style="left:0;width:{lo:.1f}%"></i><i class="soft" style="left:{lo:.1f}%;width:{max(hi - lo, 0):.1f}%"></i></div>'
                 f'<div class="vz-scale"><span>0%</span><span>50%</span><span>100%</span></div>')
        note = ("Almost no power is being wasted." if hi < 1 else
                f"Out of every 100 units of power these panels could make, about <b>{loss_text(lo, hi)}</b> are wasted.")
    else:
        note = "Not enough sure panels to estimate the power loss."
    big = "–" if lo is None else loss_text(lo, hi)
    return f"""<div class="vz-hero">
<div class="vz-hero-l"><span class="vz-chip" style="background:{c};color:{tc}"><b>{ic}</b>{lab.upper()}</span>
<h2>{escape(title)}</h2><p>{escape(text)}</p></div>
<div class="vz-hero-r"><div class="vz-cap">Estimated power wasted</div>
<div class="vz-big">{big}<small>%</small></div>{meter}<div class="vz-note">{note}</div></div></div>"""


def health_bar(res):
    """Tall segmented bar: how the checked panels split into healthy / needs cleaning / needs repair / not sure."""
    n = {k: sum(1 for r in res if group(r) == k) for k in LEVELS}
    tot = sum(n.values()) or 1
    segs, legend = "", ""
    for k in ("good", "warn", "crit", "none"):
        if not n[k]:
            continue
        c, tc, ic, lab = LEVELS[k]
        share = n[k] / tot * 100
        txt = f"{share:.0f}%" if share >= 14 else ""   # a block too narrow for its label prints none
        segs += f'<div style="flex:{n[k]};background:{c};color:{tc}" title="{lab}: {n[k]} panel(s), {share:.0f}%">{txt}</div>'
        legend += f'<span><i style="background:{c}"></i>{ic} {lab} · {n[k]} panel{"s" if n[k] != 1 else ""}</span>'
    desc = ", ".join(f"{LEVELS[k][3]} {n[k]}" for k in LEVELS if n[k])
    return f'<div class="vz-seg" role="img" aria-label="Panel health: {desc}">{segs}</div><div class="vz-legend">{legend}</div>'


def condition_bars(res):
    """Ranked horizontal bars, one hue: how many panels have each condition."""
    cnt = {}
    for r in res:
        cnt[r["label"]] = cnt.get(r["label"], 0) + 1
    rows = sorted(cnt.items(), key=lambda kv: -kv[1])
    mx = max(cnt.values()) if cnt else 1
    out = ""
    for k, v in rows:
        ic, name, meaning, _ = COND.get(k, COND["uncertain"])
        out += (f'<div class="vz-row" title="{name}: {v} panel(s)"><div class="vz-name"><b>{ic} {name}</b>'
                f'<span>{meaning}</span></div><div class="vz-bar"><i style="width:{v / mx * 100:.0f}%"></i></div>'
                f'<div class="vz-val">{v}</div></div>')
    return out


def actions(res):
    """What to do, most urgent first, one row per condition found."""
    by = {}
    for r in res:
        if r["valid"]:
            by.setdefault(r["label"], []).append(r)
    order = {"high": 0, "medium": 1, "low": 2}
    out = ""
    for k, rs in sorted(by.items(), key=lambda kv: (order[kv[1][0]["severity"]], -kv[1][0]["hi"])):
        lvl, ic, lab = ACTION[rs[0]["severity"]]
        c, tc, *_ = LEVELS[lvl]
        icon, name, _, _ = COND[k]
        out += (f'<div class="vz-act"><span class="vz-chip" style="background:{c};color:{tc}"><b>{ic}</b>{lab}</span>'
                f'<div><b>{icon} {name}</b> · {len(rs)} panel{"s" if len(rs) != 1 else ""}'
                f'<div class="vz-sub">{escape(rs[0]["advice"])}</div>'
                f'<div class="vz-sub">Power wasted on each: about {loss_text(rs[0]["lo"], rs[0]["hi"])}%</div></div></div>')
    return out or '<div class="vz-sub">Nothing to do.</div>'


def panel_card(r):
    """Text part of one panel card (the photo itself is drawn by Streamlit above it)."""
    c, tc, ic, lab = LEVELS[group(r)]
    icon, name, _, _ = COND.get(r["label"], COND["uncertain"])
    h = health(r)
    bar = (f'<div class="vz-track thin" style="--c:{c}" title="Health {h}/100"><i style="left:0;width:{h}%"></i></div>'
           f'<div class="vz-sub">Health {h}/100 · wasted {loss_text(r["lo"], r["hi"])}%</div>') if h is not None else \
        '<div class="vz-sub">Not counted in the total</div>'
    eye = '<div class="vz-eye">👁 Please check by eye</div>' if r["review"] else ""
    return (f'<div class="vz-pc"><b>Panel {r["id"] + 1}</b> <span class="vz-chip sm" style="background:{c};color:{tc}"><b>{ic}</b>{lab}</span>'
            f'<div>{icon} {name} <span class="vz-sub">({r["conf"]:.0%} sure)</span></div>{bar}{eye}</div>')


CSS = """<style>
.vz-chip{display:inline-flex;align-items:center;gap:.4rem;padding:.25rem .7rem;border-radius:99px;font-weight:700;font-size:.78rem;letter-spacing:.04em;white-space:nowrap}
.vz-chip b{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;background:rgba(255,255,255,.28);font-size:.72rem}
.vz-chip[style*="#fab219"] b{background:rgba(0,0,0,.14)}
.vz-chip.sm{font-size:.68rem;padding:.12rem .5rem}.vz-chip.sm b{width:15px;height:15px;font-size:.62rem}
.vz-hero{display:grid;grid-template-columns:1.1fr 1fr;gap:1.4rem;align-items:center;padding:1.6rem 1.8rem;border-radius:22px;background:#fff;
 border:1px solid var(--line);box-shadow:0 10px 30px rgba(31,42,68,.07)}
@media(max-width:800px){.vz-hero{grid-template-columns:1fr}}
.vz-hero h2{margin:.7rem 0 .3rem;font-size:1.7rem;line-height:1.15;letter-spacing:-.02em;font-weight:800;padding:0;color:var(--ink)}
.vz-hero p{margin:0;color:var(--muted);font-size:1.02rem;line-height:1.5}
.vz-cap{color:var(--muted);font-size:.8rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em}
.vz-big{font-size:4rem;font-weight:800;letter-spacing:-.04em;line-height:1.05;margin:.1rem 0 .6rem}.vz-big small{font-size:1.8rem;margin-left:.1rem;color:var(--muted)}
.vz-track{position:relative;height:14px;border-radius:99px;background:color-mix(in srgb,var(--c) 16%,#fff);overflow:hidden}
.vz-track.thin{height:8px}.vz-track i{position:absolute;top:0;bottom:0;background:var(--c)}.vz-track i.soft{background:color-mix(in srgb,var(--c) 45%,#fff)}
.vz-scale{display:flex;justify-content:space-between;color:var(--muted);font-size:.72rem;margin-top:.25rem}
.vz-note{margin-top:.6rem;color:var(--ink);font-size:.95rem;line-height:1.45}
.vz-h{font-size:1.05rem;font-weight:700;margin:0 0 .15rem}.vz-sub{color:var(--muted);font-size:.84rem;line-height:1.4}
.vz-seg{display:flex;gap:2px;height:28px;border-radius:8px;overflow:hidden;margin:.6rem 0 .6rem}
.vz-seg div{display:flex;align-items:center;padding-left:.55rem;font-weight:700;font-size:.8rem;min-width:4px;border-radius:4px}
.vz-legend{display:flex;flex-wrap:wrap;gap:.4rem 1rem;font-size:.84rem;color:var(--ink)}
.vz-legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:.35rem}
.vz-row{display:grid;grid-template-columns:minmax(150px,1.3fr) 2fr 2rem;gap:.8rem;align-items:center;padding:.55rem 0;border-bottom:1px solid var(--line)}
.vz-row:last-child{border:none}.vz-name{font-size:.92rem;line-height:1.3}.vz-name b,.vz-name span{display:block}.vz-name span{color:var(--muted);font-size:.78rem;margin-top:.1rem}
.vz-bar{height:10px;background:#eef2f9;border-radius:99px}.vz-bar i{display:block;height:100%;background:#2a78d6;border-radius:0 4px 4px 0}
.vz-val{font-weight:700;text-align:right}
.vz-act{display:flex;gap:.9rem;align-items:flex-start;padding:.8rem 0;border-bottom:1px solid var(--line)}.vz-act:last-child{border:none}
.vz-act .vz-chip{min-width:108px;justify-content:center;margin-top:.1rem}
.vz-pc{padding:.5rem .1rem 1rem;font-size:.9rem;line-height:1.5}.vz-eye{margin-top:.3rem;font-size:.78rem;color:#a15c00;font-weight:600}
.vz-legend-note{color:var(--muted);font-size:.78rem;margin-top:.4rem}
</style>"""
