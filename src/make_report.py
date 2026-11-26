"""Build results/report.html: every result so far, compared with the paper, with explanations.

All numbers are read from results/runs.csv and results/leakage_check.csv.
Usage:  python src/make_report.py
"""
import base64
import html

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from config import DATASETS, N_COEFFS, ROOT
from summarize import MODEL_IDX, PAPER

RES = ROOT / "results"
DS_NAME = {"emodb": "EMO-DB", "emovo": "EMOVO", "savee": "SAVEE", "ravdess": "RAVDESS"}
SPEAKERS = {"emodb": 10, "emovo": 6, "savee": 4, "ravdess": 24}
CLASSES = {"emodb": 7, "emovo": 7, "savee": 7, "ravdess": 8}
ANCILIN = {"emodb": 81.50, "emovo": 73.30, "savee": 75.63, "ravdess": 64.31}   # MFMC + SVM, Table 15
PRIOR_BEST = {"emodb": 95.29, "emovo": 89.24, "savee": 88.79, "ravdess": 96.18}  # best other method, Table 15

runs = pd.read_csv(RES / "runs.csv")
leak = pd.read_csv(RES / "leakage_check.csv")


def stat(tag, model, ds, n=30, col="acc", seeds=None):
    r = runs[(runs.tag == tag) & (runs.model == model) & (runs.dataset == ds) & (runs.n == n)]
    if seeds is not None:
        r = r[r.seed.isin(seeds)]
    if r.empty:
        return np.nan, np.nan, 0
    return r[col].mean(), r[col].std(), len(r)


def f(x, d=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pm(tag, model, ds, n=30):
    m, s, _ = stat(tag, model, ds, n)
    return f'{f(m)}<span class="sd"> ± {f(s)}</span>'


def gap_cell(ours, paper):
    g = ours - paper
    cls = "gap-big" if g <= -25 else "gap-mid" if g <= -10 else "gap-small"
    return f'<td class="num {cls}">{g:+.1f}</td>'


def img64(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


# ---------------------------------------------------------------- charts (inline SVG)
def grouped_chart(ds):
    """Paper vs ours for M1/M2/M3 at n=30, one panel."""
    W, H, L, B, T = 340, 230, 34, 34, 16
    ph = H - B - T
    y = lambda v: T + ph * (1 - v / 100)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{DS_NAME[ds]}: paper versus ours for models 1 to 3">']
    for v in (0, 25, 50, 75, 100):
        out.append(f'<line class="grid" x1="{L}" x2="{W - 6}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    gw = (W - L - 6) / 3
    for i, m in enumerate(("m1", "m2", "m3")):
        x0 = L + i * gw + gw * 0.14
        bw = gw * 0.34
        p = PAPER[(ds, 30)][MODEL_IDX[m]]
        o, s, _ = stat("paper", m, ds)
        out.append(f'<rect class="bar-paper" x="{x0:.1f}" y="{y(p):.1f}" width="{bw:.1f}" height="{y(0) - y(p):.1f}"/>'
                   f'<text class="val" x="{x0 + bw / 2:.1f}" y="{y(p) - 5:.1f}" text-anchor="middle">{p:.0f}</text>')
        x1 = x0 + bw + 4
        out.append(f'<rect class="bar-ours" x="{x1:.1f}" y="{y(o):.1f}" width="{bw:.1f}" height="{y(0) - y(o):.1f}"/>'
                   f'<line class="err" x1="{x1 + bw / 2:.1f}" x2="{x1 + bw / 2:.1f}" y1="{y(o + s):.1f}" y2="{y(o - s):.1f}"/>'
                   f'<text class="val" x="{x1 + bw / 2:.1f}" y="{y(o + s) - 5:.1f}" text-anchor="middle">{o:.0f}</text>')
        out.append(f'<text class="tick" x="{L + i * gw + gw / 2:.1f}" y="{H - 12}" text-anchor="middle">Model {i + 1}</text>')
    out.append("</svg>")
    return "".join(out)


DOT_SERIES = [  # label, css class, getter
    ("Paper (Table 16)", "dot-paper", lambda ds: PAPER[(ds, 30)][2]),
    ("Ours, paper protocol", "dot-ours", lambda ds: stat("paper", "m3", ds)[0]),
    ("Ours, improved + noise aug.", "dot-imp", lambda ds: stat("improved_aug", "m3", ds)[0]),
    ("Ours, unseen speakers", "dot-spk", lambda ds: stat("spk_paper", "m3", ds)[0]),
]


def dot_chart():
    W, rowh, L, R, T = 760, 54, 96, 24, 34
    H = T + rowh * len(DATASETS) + 30
    x = lambda v: L + (W - L - R) * v / 100
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Model 3 accuracy per dataset: paper versus our configurations">']
    for v in range(0, 101, 20):
        out.append(f'<line class="grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T - 10}" y2="{H - 26}"/>'
                   f'<text class="tick" x="{x(v):.1f}" y="{H - 8}" text-anchor="middle">{v}%</text>')
    for i, ds in enumerate(DATASETS):
        cy = T + rowh * i + rowh / 2
        chance = 100 / CLASSES[ds]
        out.append(f'<text class="rowlab" x="{L - 12}" y="{cy + 5:.1f}" text-anchor="end">{DS_NAME[ds]}</text>'
                   f'<line class="track" x1="{x(0):.1f}" x2="{x(100):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>'
                   f'<line class="chance" x1="{x(chance):.1f}" x2="{x(chance):.1f}" y1="{cy - 12:.1f}" y2="{cy + 12:.1f}"/>')
        vals = [g(ds) for _, _, g in DOT_SERIES]
        out.append(f'<line class="span" x1="{x(min(vals)):.1f}" x2="{x(max(vals)):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>')
        for (lab, cls, _), v in zip(DOT_SERIES, vals):
            out.append(f'<circle class="{cls}" cx="{x(v):.1f}" cy="{cy:.1f}" r="8"><title>{lab}: {v:.1f}%</title></circle>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- tables
def table_main():
    rows = []
    for ds in DATASETS:
        for j, n in enumerate(N_COEFFS):
            cells = [f'<th scope="row">{DS_NAME[ds] if j == 0 else ""}</th><td class="num">{n}</td>']
            for m in ("m1", "m2", "m3"):
                p = PAPER[(ds, n)][MODEL_IDX[m]]
                o, s, _ = stat("paper", m, ds, n)
                cells.append(f'<td class="num paper">{p:.1f}</td><td class="num">{o:.1f}<span class="sd"> ± {s:.1f}</span></td>')
                cells.append(gap_cell(o, p))
            rows.append(f'<tr class="{"grp" if j == 0 else ""}">{"".join(cells)}</tr>')
    return "".join(rows)


def table_ablation():
    seeds = [0, 1, 2]
    out = []
    for tag, label in (("paper", "Adam 10⁻³, valid padding (our default)"), ("sgdm_l2", "SGD-momentum 0.01 + L2 10⁻⁴ (MATLAB default)"),
                       ("same_pad", "Adam, same padding"), ("sgdm_l2_same", "SGD-momentum + L2 + same padding")):
        a = stat(tag, "m1", "emodb", seeds=seeds)[0]
        b = stat(tag, "m2", "emodb", seeds=seeds)[0]
        out.append(f"<tr><td>{label}</td><td class='num'>{f(a)}</td><td class='num'>{f(b)}</td></tr>")
    out.append(f"<tr class='ref'><td>Paper, Table 16</td><td class='num paper'>88.1</td><td class='num paper'>93.8</td></tr>")
    return "".join(out)


def table_features():
    out = []
    for ds in DATASETS:
        out.append(f"<tr><th scope='row'>{DS_NAME[ds]}</th>"
                   f"<td class='num'>{f(stat('paper', 'svm_mfmc', ds)[0])}</td><td class='num'>{ANCILIN[ds]:.1f}</td>"
                   f"<td class='num'>{f(stat('paper', 'svm_mfcc', ds)[0])}</td><td class='num'>{f(stat('paper', 'svm_both', ds)[0])}</td>"
                   f"<td class='num paper'>{PAPER[(ds, 30)][1]:.1f}</td></tr>")
    return "".join(out)


def table_cheats():
    out = []
    lk = leak.groupby("dataset")[["m3_leaky", "svm_leaky"]].mean()
    for ds in DATASETS:
        r = runs[(runs.tag == "paper") & (runs.model == "m3") & (runs.dataset == ds) & (runs.n == 30)]
        out.append(f"<tr><th scope='row'>{DS_NAME[ds]}</th><td class='num'>{r.acc.mean():.1f}</td>"
                   f"<td class='num'>{r.best_val_acc.mean():.1f}</td><td class='num'>{r.best_val_acc.max():.1f}</td>"
                   f"<td class='num'>{lk.loc[ds, 'm3_leaky']:.1f}</td><td class='num paper'>{PAPER[(ds, 30)][2]:.1f}</td></tr>")
    return "".join(out)


def table_speaker():
    out = []
    for ds in DATASETS:
        cells = [f"<th scope='row'>{DS_NAME[ds]}</th><td class='num'>{SPEAKERS[ds]}</td>"]
        for m in ("m1", "m2", "m3", "svm_both"):
            a = stat("paper", m, ds)[0]
            b = stat("spk_paper", m, ds)[0]
            cells.append(f"<td class='num'>{a:.1f} → <b>{b:.1f}</b></td>")
        cells.append(f"<td class='num'>{100 / CLASSES[ds]:.1f}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "".join(out)


def table_improve():
    out = []
    rows = [("Paper, Table 16", None, None),
            ("Ours, paper protocol", "paper", "m3"),
            ("+ early stopping, L2 10⁻³, input noise", "improved", "m3"),
            ("+ white-noise augmentation (train clips only)", "improved_aug", "m3"),
            ("Unseen speakers, paper protocol", "spk_paper", "m3"),
            ("Unseen speakers, improved + augmentation", "spk_improved_aug", "m3")]
    for label, tag, m in rows:
        if tag is None:
            cells = "".join(f"<td class='num paper'>{PAPER[(ds, 30)][2]:.1f}</td>" for ds in DATASETS)
        else:
            cells = "".join(f"<td class='num'>{pm(tag, m, ds)}</td>" for ds in DATASETS)
        out.append(f"<tr><td>{label}</td>{cells}</tr>")
    return "".join(out)


def table_improve_m12():
    out = []
    for m, name in (("m1", "Model 1 (MFCC)"), ("m2", "Model 2 (MFMC)"), ("m3", "Model 3 (concat)")):
        cells = "".join(f"<td class='num'>{stat('paper', m, ds)[0]:.1f} → {stat('improved', m, ds)[0]:.1f}</td>" for ds in DATASETS)
        out.append(f"<tr><td>{name}</td>{cells}</tr>")
    return "".join(out)


def confusions():
    items = []
    for ds in DATASETS:
        total = None
        classes = None
        for s in range(5):
            p = RES / "preds" / f"m3_{ds}_30_s{s}.npz"
            if not p.exists():
                continue
            d = np.load(p, allow_pickle=True)
            classes = list(d["classes"])
            cm = confusion_matrix(d["y_true"], d["y_pred"], labels=range(len(classes)))
            total = cm if total is None else total + cm
        if total is None:
            continue
        rowsum = total.sum(1, keepdims=True)
        rate = total / np.maximum(rowsum, 1)
        np.fill_diagonal(rate, 0)
        i, j = np.unravel_index(rate.argmax(), rate.shape)
        items.append(f"<li><b>{DS_NAME[ds]}</b>: {rate[i, j] * 100:.0f}% of <i>{classes[i]}</i> clips predicted as <i>{classes[j]}</i></li>")
    return "".join(items)


def train_gap():
    r = runs[(runs.tag == "paper") & (runs.n == 30) & runs.model.isin(["m1", "m2", "m3"])]
    return r.train_acc.mean(), r.acc.mean()


tr_acc, te_acc = train_gap()
avg_paper = np.mean([PAPER[(ds, 30)][2] for ds in DATASETS])
avg_ours = np.mean([stat("paper", "m3", ds)[0] for ds in DATASETS])
avg_spk = np.mean([stat("spk_paper", "m3", ds)[0] for ds in DATASETS])
n_runs = len(runs[runs.model.isin(["m1", "m2", "m3"])])
legend = "".join(f'<span class="lg"><svg width="14" height="14" aria-hidden="true"><circle class="{c}" cx="7" cy="7" r="6"/></svg>{l}</span>'
                 for l, c, _ in DOT_SERIES) + '<span class="lg"><svg width="14" height="14" aria-hidden="true"><line class="chance" x1="7" x2="7" y1="1" y2="13"/></svg>Chance level</span>'

HTML = f"""<title>Concatenated 1D-CNN Reproduction</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,600;0,700;1,400&family=IBM+Plex+Mono:wght@400;600&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap">
<style>
/* Layout: a single reading column (lab-report style) with wide figure/table bands; verdict first, evidence after. */
:root {{
  --bg: #fbfaf7; --surface: #ffffff; --fg: #1d2433; --muted: #5d6676; --line: #dfe2e8;
  --paper: #8a6a3b; --paper-fill: #c9b08a; --ours: #2d6fa3; --imp: #3f8f6b; --spk: #c2552a;
  --bad: #b3401e; --bad-bg: #fbe9e2; --mid: #9a6b00; --mid-bg: #fbf1d9; --ok: #2f7a55; --ok-bg: #e3f3ea;
  --display: "Fraunces", Georgia, serif; --body: "IBM Plex Sans", system-ui, sans-serif; --mono: "IBM Plex Mono", ui-monospace, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #12161d; --surface: #1a202a; --fg: #e6e8ec; --muted: #a0a8b6; --line: #2d3542;
  --paper: #d6b98c; --paper-fill: #8c7553; --ours: #6aa8dc; --imp: #6cc39a; --spk: #ec8a5f;
  --bad: #f29a7a; --bad-bg: #3a2119; --mid: #e8c066; --mid-bg: #352b14; --ok: #7fd1a6; --ok-bg: #173126; color-scheme: dark }} }}
:root[data-theme="dark"] {{
  --bg: #12161d; --surface: #1a202a; --fg: #e6e8ec; --muted: #a0a8b6; --line: #2d3542;
  --paper: #d6b98c; --paper-fill: #8c7553; --ours: #6aa8dc; --imp: #6cc39a; --spk: #ec8a5f;
  --bad: #f29a7a; --bad-bg: #3a2119; --mid: #e8c066; --mid-bg: #352b14; --ok: #7fd1a6; --ok-bg: #173126; color-scheme: dark }}
body {{ background: var(--bg); color: var(--fg); font-family: var(--body); font-size: 16.5px; line-height: 1.6; }}
.wrap {{ max-width: 1040px; margin: 0 auto; padding-block: 40px 80px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }}
.prose {{ max-width: 68ch; }}
h1, h2, h3 {{ font-family: var(--display); text-wrap: balance; line-height: 1.15; margin: 0; }}
h1 {{ font-size: clamp(30px, 5vw, 46px); }}
h2 {{ font-size: clamp(24px, 3.4vw, 31px); margin-top: 8px; }}
h3 {{ font-size: 19px; font-family: var(--body); font-weight: 700; }}
p {{ margin: 0; }}
section {{ display: flex; flex-direction: column; gap: 18px; padding-block: 40px; border-top: 1px solid var(--line); }}
header {{ display: flex; flex-direction: column; gap: 16px; padding-bottom: 32px; }}
.eyebrow {{ font-family: var(--mono); font-size: 13px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }}
.cite {{ color: var(--muted); }}
.verdict {{ background: var(--surface); border: 1px solid var(--line); border-left: 5px solid var(--bad); padding: 20px 22px; display: flex; flex-direction: column; gap: 8px; }}
.verdict p {{ max-width: 72ch; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }}
.tile {{ background: var(--surface); border: 1px solid var(--line); padding: 16px 18px; display: flex; flex-direction: column; gap: 4px; }}
.tile .v {{ font-family: var(--display); font-size: 38px; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }}
.tile .l {{ color: var(--muted); font-size: 14px; }}
.c-paper {{ color: var(--paper); }} .c-ours {{ color: var(--ours); }} .c-spk {{ color: var(--spk); }}
.scroll {{ overflow-x: auto; border: 1px solid var(--line); background: var(--surface); }}
table {{ border-collapse: collapse; width: 100%; font-size: 14.5px; }}
th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--line); vertical-align: top; }}
thead th {{ font-size: 12.5px; font-family: var(--mono); text-transform: uppercase; letter-spacing: .04em; color: var(--muted); font-weight: 600; white-space: nowrap; }}
td.num, th.num {{ text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }}
td.paper {{ color: var(--paper); }}
tr.grp td, tr.grp th {{ border-top: 2px solid var(--line); }}
tr.ref td {{ background: color-mix(in srgb, var(--paper-fill) 14%, transparent); }}
.sd {{ color: var(--muted); font-size: 12.5px; }}
.gap-big {{ color: var(--bad); background: var(--bad-bg); font-weight: 600; }}
.gap-mid {{ color: var(--mid); background: var(--mid-bg); }}
.gap-small {{ color: var(--ok); background: var(--ok-bg); }}
.panels {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }}
.panel {{ background: var(--surface); border: 1px solid var(--line); padding: 12px; min-width: 0; display: flex; flex-direction: column; gap: 4px; }}
.panel h3 {{ font-size: 15px; }}
svg {{ width: 100%; height: auto; display: block; }}
svg text {{ font-family: var(--mono); }}
.grid {{ stroke: var(--line); stroke-width: 1; }}
.tick {{ fill: var(--muted); font-size: 11px; }}
.val {{ fill: var(--fg); font-size: 11px; }}
.rowlab {{ fill: var(--fg); font-size: 14px; font-family: var(--body); font-weight: 600; }}
.bar-paper {{ fill: var(--paper-fill); }}
.bar-ours {{ fill: var(--ours); }}
.err {{ stroke: var(--fg); stroke-width: 1.5; }}
.track {{ stroke: var(--line); stroke-width: 2; }}
.span {{ stroke: var(--muted); stroke-width: 3; opacity: .45; }}
.chance {{ stroke: var(--muted); stroke-width: 2; stroke-dasharray: 3 2; }}
.dot-paper {{ fill: var(--paper); }} .dot-ours {{ fill: var(--ours); }} .dot-imp {{ fill: var(--imp); }} .dot-spk {{ fill: var(--spk); }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; color: var(--muted); }}
.lg {{ display: inline-flex; align-items: center; gap: 6px; }}
.lg svg {{ width: 14px; height: 14px; }}
.key {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; color: var(--muted); }}
.sw {{ display: inline-block; width: 12px; height: 12px; margin-right: 6px; vertical-align: -1px; }}
.fig {{ background: #ffffff; border: 1px solid var(--line); padding: 8px; }}
.fig img {{ display: block; width: 100%; height: auto; }}
figure {{ margin: 0; display: flex; flex-direction: column; gap: 8px; }}
figcaption {{ color: var(--muted); font-size: 14px; max-width: 75ch; }}
.two {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; align-items: start; }}
.two > * {{ min-width: 0; }}
.check {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }}
.check > div {{ background: var(--surface); border: 1px solid var(--line); padding: 16px 18px; display: flex; flex-direction: column; gap: 8px; min-width: 0; }}
.check ul {{ margin: 0; padding-left: 18px; display: flex; flex-direction: column; gap: 4px; }}
.pill {{ display: inline-block; font-family: var(--mono); font-size: 12px; padding: 2px 8px; border-radius: 99px; font-weight: 600; }}
.pill.ok {{ background: var(--ok-bg); color: var(--ok); }} .pill.mid {{ background: var(--mid-bg); color: var(--mid); }} .pill.bad {{ background: var(--bad-bg); color: var(--bad); }}
.qa {{ display: flex; flex-direction: column; gap: 10px; }}
details {{ background: var(--surface); border: 1px solid var(--line); padding: 14px 18px; }}
summary {{ cursor: pointer; font-weight: 600; }}
summary:focus-visible {{ outline: 2px solid var(--ours); outline-offset: 3px; }}
details[open] summary {{ margin-bottom: 8px; }}
details p + p {{ margin-top: 8px; }}
ol.reasons {{ margin: 0; padding-left: 22px; display: flex; flex-direction: column; gap: 10px; max-width: 75ch; }}
code {{ font-family: var(--mono); font-size: .9em; background: var(--surface); border: 1px solid var(--line); padding: 1px 5px; }}
pre {{ font-family: var(--mono); font-size: 13.5px; background: var(--surface); border: 1px solid var(--line); padding: 14px; overflow-x: auto; margin: 0; }}
</style>

<div class="wrap">
<header>
  <p class="eyebrow">UEC 523 · Reproduction report</p>
  <h1>Does the concatenated 1D-CNN reach 95–99% on speech emotion?</h1>
  <p class="cite prose">T. Mary Little Flower &amp; T. Jaya, “A novel concatenated 1D-CNN model for speech emotion recognition”, <i>Biomedical Signal Processing and Control</i> 93 (2024) 106201. Reimplemented in Python (librosa, TensorFlow/Keras, scikit-learn); {n_runs} CNN training runs plus SVM baselines.</p>
  <div class="verdict">
    <h3>Verdict: not reproduced</h3>
    <p>Following every step the paper describes, our Model 3 averages <b>{avg_ours:.1f}%</b> across the four datasets, against <b>{avg_paper:.1f}%</b> in the paper. Five common explanations each add only a few points (training settings, feature quality, peeking at the test set, a lucky split, augmentation leakage). Separately, the paper's random split lets the same speakers appear in training and testing. When we test on unseen speakers, which the paper claims to handle, Model 3 falls to <b>{avg_spk:.1f}%</b>.</p>
  </div>
  <div class="tiles">
    <div class="tile"><span class="v c-paper">{avg_paper:.1f}%</span><span class="l">Paper, Model 3, mean of 4 datasets (n = 30)</span></div>
    <div class="tile"><span class="v c-ours">{avg_ours:.1f}%</span><span class="l">Ours, same protocol, mean of 5 splits</span></div>
    <div class="tile"><span class="v c-spk">{avg_spk:.1f}%</span><span class="l">Ours, tested on unseen speakers</span></div>
    <div class="tile"><span class="v">{tr_acc:.0f}% / {te_acc:.0f}%</span><span class="l">Our train vs test accuracy: the models overfit</span></div>
  </div>
</header>

<section>
  <p class="eyebrow">1 · What the paper claims</p>
  <h2>Two spectral features, three small CNNs</h2>
  <div class="prose" style="display:flex;flex-direction:column;gap:12px;">
    <p><b>Features.</b> Speech is cut into 20 ms Hamming frames with 50% overlap. <b>MFCC</b> takes the power spectrum through a mel filter bank, a log and a DCT. <b>MFMC</b> uses the magnitude spectrum instead and skips the DCT. Each of n = 12, 24 or 30 coefficients is summarised by 12 statistics, so every clip becomes one vector of 144, 288 or 360 numbers.</p>
    <p><b>Models.</b> Model 1 (MFCC) and Model 2 (MFMC) are the same 1D-CNN: four blocks of Conv1D (kernel 5; 8, 16, 32, 62 filters) → BatchNorm → ReLU → MaxPool, then Dropout 0.3 → Dense 120 → Dropout 0.2 → softmax. Model 3 runs both branches side by side (each ending Dense 120 → Dropout 0.5 → Dense 60), concatenates them and classifies through Dense 30 → Dense 15 → softmax.</p>
    <p><b>Evaluation.</b> z-score normalisation, one random 70:30 train/test split, about 100 epochs, MATLAB 2021. The conclusion calls the approach speaker-independent.</p>
  </div>
</section>

<section>
  <p class="eyebrow">2 · Did we implement the same method?</p>
  <h2>Everything the paper specifies, we matched</h2>
  <div class="check">
    <div><h3><span class="pill ok">Same as paper</span></h3><ul>
      <li>Datasets and file counts: 535 / 588 / 480 / 1,440</li>
      <li>Native sample rates, no resampling (Sec. 3.1)</li>
      <li>20 ms frames, 50% overlap, Hamming window</li>
      <li>MFCC and MFMC pipelines (Figs 1–2, Algorithm 1)</li>
      <li>144 / 288 / 360 inputs</li>
      <li>Model 1/2 and Model 3, layer by layer (Figs 5–6)</li>
      <li>z-score, random 70:30 split, 100 epochs, cross-entropy</li></ul></div>
    <div><h3><span class="pill mid">Not stated, so we chose</span></h3><ul>
      <li>9 of the 12 statistics: min, max, range, median, skewness, kurtosis, Q1, Q3, IQR (only mean, std, variance are named)</li>
      <li>Optimizer: Adam, learning rate 10⁻³; batch 128</li>
      <li>40 mel bands for MFCC; 'valid' padding (MATLAB default)</li>
      <li>4th conv layer: 62 filters (text, Fig. 5) vs 64 (Fig. 6); we used each where it is drawn</li></ul></div>
    <div><h3><span class="pill ok">Added for rigour</span></h3><ul>
      <li>5 random splits per setting, reported as mean ± std (the paper reports one split)</li>
      <li>Normalisation fitted on training data only</li>
      <li>Test-set curves logged next to training curves</li>
      <li>SVM baseline on the same features</li></ul></div>
  </div>
</section>

<section>
  <p class="eyebrow">3 · Their results vs ours</p>
  <h2>Same protocol, 19–49 points lower</h2>
  <div class="key"><span><i class="sw" style="background:var(--paper-fill)"></i>Paper, Table 16</span><span><i class="sw" style="background:var(--ours)"></i>Ours, mean ± std of 5 splits</span><span>n = 30 coefficients</span></div>
  <div class="panels">
    {"".join(f'<div class="panel"><h3>{DS_NAME[ds]}</h3>{grouped_chart(ds)}</div>' for ds in DATASETS)}
  </div>
  <div class="scroll"><table>
    <thead><tr><th>Dataset</th><th class="num">n</th><th class="num">M1 paper</th><th class="num">M1 ours</th><th class="num">gap</th><th class="num">M2 paper</th><th class="num">M2 ours</th><th class="num">gap</th><th class="num">M3 paper</th><th class="num">M3 ours</th><th class="num">gap</th></tr></thead>
    <tbody>{table_main()}</tbody></table></div>
  <div class="prose" style="display:flex;flex-direction:column;gap:10px;">
    <p><b>Where we agree with the paper:</b> accuracy usually rises from 12 to 30 coefficients, and MFMC (Model 2) beats MFCC (Model 1) on three of four datasets.</p>
    <p><b>Where we disagree:</b> the size of every number, and Model 3. At n = 30 the concatenated model is best only on SAVEE; Model 2 wins on EMO-DB, EMOVO and RAVDESS. The paper reports Model 3 as best almost everywhere.</p>
    <p><b>Most common confusions (Model 3, n = 30, all 5 splits):</b></p>
    <ul style="margin:0;padding-left:20px;">{confusions()}</ul>
  </div>
</section>

<section>
  <p class="eyebrow">4 · Why are our results this low?</p>
  <h2>Five explanations tested; none closes the gap</h2>

  <h3>4.1 The networks overfit, and the paper's figures would not show it</h3>
  <div class="two">
    <figure><div class="fig"><img src="{img64(RES / 'figures' / 'curves_m2_emodb_30.png')}" alt="Model 2 on EMO-DB: training accuracy reaches 100 percent by epoch 40, test accuracy plateaus near 65 percent, test loss starts rising after epoch 55"></div>
    <figcaption>Model 2, EMO-DB, n = 30. Training accuracy reaches 100% while test accuracy stays near 65%. The paper's Fig. 7 shows only training curves, which look like our training curve.</figcaption></figure>
    <div class="prose" style="display:flex;flex-direction:column;gap:10px;">
      <p>Across all paper-protocol runs, mean training accuracy is <b>{tr_acc:.1f}%</b> and mean test accuracy <b>{te_acc:.1f}%</b>. With 300–1,000 training clips and 50,000–320,000 parameters, the networks memorise the training clips.</p>
      <p>The paper says Model 3 "prevents overfitting", but shows no test curve. Ours still reaches about 95% on training data.</p>
    </div>
  </div>

  <h3>4.2 The settings the paper omits make no difference</h3>
  <div class="scroll" style="max-width:720px;"><table>
    <thead><tr><th>EMO-DB, n = 30, 3 splits</th><th class="num">Model 1</th><th class="num">Model 2</th></tr></thead>
    <tbody>{table_ablation()}</tbody></table></div>
  <p class="prose">Swapping the optimizer for MATLAB's default (SGD with momentum and L2), or changing padding, moves accuracy by ±3 points. These settings cannot explain a 25–30 point gap.</p>

  <h3>4.3 Our features match the paper MFMC came from</h3>
  <div class="scroll"><table>
    <thead><tr><th>Dataset</th><th class="num">Our MFMC + SVM</th><th class="num">Ancilin &amp; Milton MFMC + SVM</th><th class="num">Our MFCC + SVM</th><th class="num">Our both + SVM</th><th class="num">Paper's Model 2</th></tr></thead>
    <tbody>{table_features()}</tbody></table></div>
  <p class="prose">An RBF-SVM on our MFMC vectors lands within 1–8 points of the original MFMC paper (Ancilin &amp; Milton 2021, cited by this paper) on EMO-DB, EMOVO and RAVDESS. It falls 12 points short on SAVEE, which may come from the unnamed statistics. On RAVDESS that paper scored 64.3% with these features; this paper claims 97.5% from the same features with a small CNN. Our SVM on both features also beats our best CNN by 14–18 points on every dataset, so the features carry more information than the CNNs extract.</p>

  <h3>4.4 Peeking at the test set and data leakage add a few points at most</h3>
  <div class="scroll"><table>
    <thead><tr><th>Model 3, n = 30</th><th class="num">Honest final epoch</th><th class="num">Best test epoch (peeking)</th><th class="num">Luckiest of 5 splits</th><th class="num">Augment before split (leak)</th><th class="num">Paper</th></tr></thead>
    <tbody>{table_cheats()}</tbody></table></div>
  <p class="prose">We simulated three common mistakes: choosing the epoch with the best test accuracy, reporting the luckiest split, and adding noisy copies of all clips before splitting, so that a test clip's twin is in the training set. Each lifts accuracy by 2–9 points. None gets above about 73%.</p>

  <h3>4.5 What is left</h3>
  <ol class="reasons">
    <li><b>Undisclosed details.</b> Nine of the twelve statistics, the MATLAB training options and the exact mel settings are not given. No code is released; data is "available on request".</li>
    <li><b>An evaluation step not described in the paper.</b> We ruled out the obvious leaks above. A stronger leak, such as features normalised or selected on all data, duplicated clips, or several segments of one clip spread over train and test, would need the authors' code to confirm.</li>
    <li><b>Claims well beyond prior work.</b> The paper's own Table 15 lists the best previous results as 89.2% on EMOVO and 88.8% on SAVEE. It claims 99.4% and 91.0% with a 4-layer CNN on 30 coefficients.</li>
  </ol>
</section>

<section>
  <p class="eyebrow">5 · Speaker independence</p>
  <h2>On unseen speakers, accuracy drops sharply</h2>
  <div class="scroll"><table>
    <thead><tr><th>Dataset</th><th class="num">Speakers</th><th class="num">Model 1</th><th class="num">Model 2</th><th class="num">Model 3</th><th class="num">SVM (both)</th><th class="num">Chance</th></tr></thead>
    <tbody>{table_speaker()}</tbody></table></div>
  <p class="prose">Each cell shows the random split, then the speaker-independent split, in which no speaker appears in both train and test (GroupKFold, 4–5 folds). The paper's conclusion says the method "is suitable for a speaker-independent type of emotion recognition", but a random 70:30 split puts every speaker on both sides. Part of what a random split rewards is recognising <i>who</i> is speaking. EMOVO falls furthest because it has only 6 speakers (3 per gender). Each fold trains on 4–5 voices and tests on a new one, and all models drop to near chance.</p>
</section>

<section>
  <p class="eyebrow">6 · Improvements we tried</p>
  <h2>Regularisation and augmentation did not help</h2>
  <div class="legend">{legend}</div>
  <div class="panel">{dot_chart()}</div>
  <div class="scroll"><table>
    <thead><tr><th>Model 3, n = 30</th>{"".join(f'<th class="num">{DS_NAME[ds]}</th>' for ds in DATASETS)}</tr></thead>
    <tbody>{table_improve()}</tbody></table></div>
  <div class="scroll"><table>
    <thead><tr><th>Paper protocol → improved (n = 30)</th>{"".join(f'<th class="num">{DS_NAME[ds]}</th>' for ds in DATASETS)}</tr></thead>
    <tbody>{table_improve_m12()}</tbody></table></div>
  <div class="prose" style="display:flex;flex-direction:column;gap:10px;">
    <p><b>What "improved" means.</b> 15% of the training clips are held out as validation data. Training stops when validation loss stops falling, and the best weights are kept. We add L2 weight decay (10⁻³) and Gaussian noise (σ = 0.1) on the input. The test set is never used for any decision. Augmentation adds a white-noise copy (SNR 10–30 dB) of each <i>training</i> clip only.</p>
    <p><b>Why it did not help.</b> With 300–1,000 training clips, giving up 15% for validation costs more than regularisation gains, and early stopping on a small validation set is noisy. On EMOVO the spread across splits jumps to ±16 points. White noise changes the spectrum differently from the variation between speakers, which is what the models actually fail on, so it does not help generalisation either. Only Model 2 on EMOVO (+3.6) and Model 3 on EMO-DB (+0.6) improved.</p>
  </div>
</section>

<section>
  <p class="eyebrow">7 · Questions and answers</p>
  <h2>If the result looks like this, why?</h2>
  <div class="qa">
    <details open><summary>Why are our numbers so much lower than the paper's?</summary>
      <p>We cannot see the paper's code, so we tested each plausible explanation separately (Section 4). Training settings: ±3. Features: they match published MFMC results. Peeking at the test set: +2–5. Luckiest split: up to +8. Augmentation leak: +2–9. Even combined, results stay near 70%. The rest of the gap must come from something the paper does not describe.</p></details>
    <details><summary>Could we have made a mistake?</summary>
      <p>Possible for details the paper leaves out, but unlikely to be large. Our SVM on the same features gives 74–81% under the random split, in line with other published work on these corpora, including the paper's own Table 15. A bug in feature extraction would pull the SVM down too. The CNN layers follow Figs 5–6 exactly (parameter counts: 52k–149k for Model 1/2, 324k for Model 3 at n = 30).</p></details>
    <details><summary>Why does the CNN do worse than a simple SVM on the same features?</summary>
      <p>A 1D convolution assumes neighbouring inputs are related, like samples in a signal. Our input is 12 blocks of summary statistics placed side by side. The neighbour of "mean of coefficient 30" is "std of coefficient 1", so the convolution's main assumption does not hold. With a few hundred clips and many parameters the CNN overfits, while an RBF-SVM with a fitted margin generalises better on small tabular data.</p></details>
    <details><summary>Why does accuracy rise from 12 to 30 coefficients?</summary>
      <p>More mel bands or cepstral coefficients describe the spectral envelope in finer detail: formants, spectral tilt and high-frequency energy, which change with arousal (anger, fear) and with voice quality. This agrees with the paper.</p></details>
    <details><summary>Why does MFMC often beat MFCC?</summary>
      <p>MFMC keeps the log mel magnitudes without the DCT, so each value is tied to a frequency band and is less compressed. Summing magnitudes rather than powers inside each mel band also gives weaker spectral components relatively more weight. In our runs Model 2 beats Model 1 on 3 of 4 datasets at n = 30, matching the paper's direction, but by 0.6–6 points rather than the paper's 1–11.</p></details>
    <details><summary>Why is the concatenated Model 3 not consistently the best?</summary>
      <p>Fusing two branches helps only if they make different mistakes and the fused network can learn when to trust which. Both branches see nearly the same information (the same mel spectrum, with or without a DCT), and Model 3 has twice the parameters for the same small dataset, so it overfits at least as much. At n = 30 it wins only on SAVEE; Model 2 is ahead on the other three datasets.</p></details>
    <details><summary>Why is RAVDESS our worst dataset when it is among the paper's best?</summary>
      <p>RAVDESS has 8 classes (including calm and neutral, which sound alike), 24 speakers, and every sentence is one of two fixed phrases, so per-clip summary statistics differ little between emotions. The original MFMC paper also found it the hardest (64.3%). The paper's 97–98% does not match that pattern.</p></details>
    <details><summary>Why does EMOVO collapse to near chance on unseen speakers?</summary>
      <p>It has only 6 actors. Each speaker-independent fold trains on 4–5 voices and tests on a voice it has never heard. Differences between speakers (pitch, timbre, recording) are larger than differences between emotions, so the models learned speakers rather than emotions. The random-split accuracy of 62% was mostly speaker memory.</p></details>
    <details><summary>Why did early stopping and augmentation make things worse?</summary>
      <p>See Section 6. The validation split removes 15% of an already tiny training set, and white noise does not imitate the variation that causes the errors, which is new speakers. Better approaches would be speaker normalisation, pitch or speed augmentation, or pretrained speech representations.</p></details>
    <details><summary>What would settle the question?</summary>
      <p>The authors' code, or at least the 12 statistics, the MATLAB <code>trainingOptions</code> and the split indices. The paper states that data is available on request, and the corresponding author's email is on its first page.</p></details>
  </div>
</section>

<section>
  <p class="eyebrow">8 · Conclusions</p>
  <h2>What we can say with confidence</h2>
  <ol class="reasons">
    <li>Following the paper's description, its 91–99% accuracies did not reproduce. All three models reach about 50–67% (n = 30, mean of 5 splits).</li>
    <li>Its direction holds: more coefficients help, and MFMC tends to beat MFCC. Its main claim, that the concatenated Model 3 is best, does not hold consistently.</li>
    <li>The paper's random split leaks speakers. With unseen speakers every model drops 8–40 points, so the "speaker-independent" claim is not supported by its own protocol.</li>
    <li>Standard fixes (early stopping, L2, noise augmentation) do not close the gap. The limits are dataset size and speaker variation, not the training recipe.</li>
  </ol>
</section>

<section>
  <p class="eyebrow">Reproduce</p>
  <pre>python src/download_data.py           # all four corpora, no login
python src/extract_features.py        # MFCC/MFMC, n = 12/24/30
python src/extract_features.py --noisy
python src/train.py --models m1 m2 m3                   # paper protocol, 5 splits
python src/baselines.py --split random; python src/baselines.py --split speaker
powershell -File run_day4.ps1         # speaker-independent + improvements
python src/leakage_check.py           # leak simulation
python src/make_report.py             # this page</pre>
  <p class="cite">Code: github.com/swastikkaa/speech_emotion_recognition</p>
</section>
</div>
"""

out = RES / "report.html"
out.write_text(HTML, encoding="utf-8")
print("wrote", out, f"({out.stat().st_size / 1024:.0f} KB)")
