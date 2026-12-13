"""Build a self-contained HTML dashboard from a results .jsonl file.

    python -m finprobe.report --results results/results.jsonl --out results/dashboard.html
Real results get no banner. Rows flagged simulated (test doubles only) get a warning banner.
"""
from __future__ import annotations

import argparse
import base64
import html
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .skills import ALL_SKILLS, SKILL_NAMES, make_problem
from .store import read_rows

PREC = {"16bit": "16-bit", "4bit": "4-bit"}
PALETTE = ["#2a78d6", "#eb6834", "#2e9e6b", "#9a5bd0", "#c9a227", "#888888"]


def load_df(path):
    df = pd.DataFrame(read_rows(path))
    df["config"] = df["model"] + " (" + df["precision"].map(PREC).fillna(df["precision"]) + ")"
    df["correct"] = df["label"] == "correct"
    return df


def boot_ci(values, rng, B=1000):
    arr = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(arr), (B, len(arr)))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return lo, hi


def per_problem(df):
    """One accuracy value per problem (mean over its samples): problems, not samples, are the unit."""
    return df.groupby(["config", "skill", "level", "problem_id"])["correct"].mean().reset_index()


def accuracy_table(df, rng):
    pp = per_problem(df)
    configs = sorted(df["config"].unique())
    cells = {}
    for (cfg, skill), g in pp.groupby(["config", "skill"]):
        lo, hi = boot_ci(g["correct"], rng)
        cells[(cfg, skill)] = (g["correct"].mean(), lo, hi)
    return configs, cells


def breaking_points(df, threshold):
    acc = df.groupby(["config", "skill", "level"])["correct"].mean().reset_index()
    out = {}
    for (cfg, skill), g in acc.groupby(["config", "skill"]):
        below = g[g["correct"] < threshold].sort_values("level")
        out[(cfg, skill)] = f"level {int(below.iloc[0]['level'])}" if len(below) else "not reached"
    return out


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def sweep_figure(df, threshold):
    acc = df.groupby(["config", "model", "precision", "skill", "level"])["correct"].mean().reset_index()
    models = sorted(df["model"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharey=True)
    flat = axes.flatten()
    for ax, skill in zip(flat, ALL_SKILLS):
        for cfg, g in acc[acc["skill"] == skill].groupby("config"):
            m, p = g["model"].iloc[0], g["precision"].iloc[0]
            ax.plot(g["level"], g["correct"] * 100, color=PALETTE[models.index(m) % len(PALETTE)],
                    linestyle="-" if p == "16bit" else "--", marker="o" if p == "16bit" else "D",
                    markersize=4, linewidth=2, label=cfg)
        ax.axhline(threshold * 100, color="#999", linewidth=1, linestyle=":")
        ax.set_title(SKILL_NAMES[skill], fontsize=11)
        ax.set_xticks(sorted(df["level"].unique()))
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("Difficulty level")
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)")
    handles, labels = flat[0].get_legend_handles_labels()
    flat[5].axis("off")
    flat[5].legend(handles, labels, loc="center", frameon=False, fontsize=10, title="Model (precision)")
    fig.tight_layout()
    return fig_to_b64(fig)


def shade(x):
    """Cell colour from accuracy (light red -> light green), readable in light and dark pages."""
    r, g = int(255 - 90 * x), int(165 + 60 * x)
    return f"rgb({r},{g},170)"


def build_html(df, results_name, threshold=0.5, seed=0):
    rng = np.random.default_rng(seed)
    sim = df["simulated"].fillna(False).astype(bool) if "simulated" in df else pd.Series(False, index=df.index)
    banner = ""
    if sim.all():
        banner = ("<div class='banner'><b>SIMULATED RESULTS.</b> The \"models\" here are scripts that imitate "
                  "typical mistakes. This page shows the pipeline and the report format only. "
                  "The numbers say nothing about any real model.</div>")
    elif sim.any():
        banner = "<div class='banner'><b>Mixed data:</b> some rows are simulated. Do not draw conclusions.</div>"

    configs, cells = accuracy_table(df, rng)
    n_prob = df.groupby(["skill", "level", "problem_id"]).ngroups
    n_samples = int(df["sample"].nunique())

    # overview
    ov = df.groupby("config").agg(acc=("correct", "mean"), unp=("label", lambda s: (s == "unparseable").mean()),
                                  n=("label", "size"))
    ov_rows = "".join(f"<tr><td>{html.escape(c)}</td><td>{r.acc*100:.1f}%</td><td>{r.unp*100:.1f}%</td>"
                      f"<td>{int(r.n):,}</td></tr>" for c, r in ov.iterrows())

    # accuracy table
    head = "".join(f"<th>{html.escape(c)}</th>" for c in configs)
    body = ""
    for skill in ALL_SKILLS:
        tds = ""
        for c in configs:
            a, lo, hi = cells[(c, skill)]
            tds += f"<td style='background:{shade(a)};color:#111'>{a*100:.0f}% <small>({lo*100:.0f}-{hi*100:.0f})</small></td>"
        body += f"<tr><td>{SKILL_NAMES[skill]}</td>{tds}</tr>"

    # 16 vs 4 bit change
    drops = ""
    models = sorted(df["model"].unique())
    for skill in ALL_SKILLS:
        tds = ""
        for m in models:
            a16 = cells.get((f"{m} (16-bit)", skill)); a4 = cells.get((f"{m} (4-bit)", skill))
            tds += (f"<td>{(a4[0]-a16[0])*100:+.1f}</td>" if a16 and a4 else "<td>-</td>")
        drops += f"<tr><td>{SKILL_NAMES[skill]}</td>{tds}</tr>"
    drop_head = "".join(f"<th>{html.escape(m)}</th>" for m in models)

    # breaking points
    bp = breaking_points(df, threshold)
    bp_head = "".join(f"<th>{html.escape(c)}</th>" for c in configs)
    bp_rows = "".join("<tr><td>%s</td>%s</tr>" % (SKILL_NAMES[s], "".join(f"<td>{bp[(c, s)]}</td>" for c in configs))
                      for s in ALL_SKILLS)

    # failure labels
    fails = df[~df["correct"]]
    fl = fails.groupby(["skill", "label"]).size().reset_index(name="n")
    fl["share"] = fl["n"] / fl.groupby("skill")["n"].transform("sum")
    fl_rows = ""
    for skill in ALL_SKILLS:
        for _, r in fl[fl["skill"] == skill].sort_values("n", ascending=False).iterrows():
            fl_rows += (f"<tr><td>{SKILL_NAMES[skill]}</td><td>{html.escape(r['label'])}</td>"
                        f"<td>{int(r['n']):,}</td><td>{r['share']*100:.0f}%</td></tr>")

    # failure card
    cand = df[(df["skill"] == "compound_interest") & (df["label"] == "wrong: used simple interest")]
    if cand.empty:
        cand = fails
    card = ""
    if len(cand):
        r = cand.iloc[0]
        p = make_problem(r["skill"], int(r["level"]), int(r["problem_id"]))
        card = (f"<div class='card'><b>Failure card</b><br>Model: {html.escape(r['config'])}<br>"
                f"Problem: {html.escape(p.text)}<br>Correct answer: <b>{p.truth:,.2f}</b><br>"
                f"Reply: <i>{html.escape(r['reply'])}</i><br>Checker label: <b>{html.escape(r['label'])}</b></div>")

    fig = sweep_figure(df, threshold)
    css = """
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--card:#f6f6f4}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1c;--fg:#eee;--mut:#aaa;--line:#444;--card:#262626}}
body{font-family:system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--fg);max-width:1000px;margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:26px}h2{font-size:19px;margin-top:30px;border-bottom:1px solid var(--line);padding-bottom:4px}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}
small{color:#333}.mut{color:var(--mut);font-size:13px}.banner{background:#ffe9b0;color:#4a3500;border:1px solid #d9a400;padding:10px 14px;border-radius:6px;margin:12px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:10px 0}img{max-width:100%}
.wrap{overflow-x:auto}"""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FinProbe dashboard</title><style>{css}</style></head><body>
<h1>FinProbe dashboard</h1>{banner}
<p class="mut">Source: {html.escape(results_name)} &middot; {n_prob:,} distinct problems &middot; {n_samples} answers each &middot; {len(df):,} answers in total</p>
<h2>1. Overview</h2><div class="wrap"><table><tr><th>Model (precision)</th><th>Accuracy</th><th>Unparseable</th><th>Answers</th></tr>{ov_rows}</table></div>
<h2>2. Accuracy by skill</h2><p class="mut">Mean over all difficulty levels, with 95% bootstrap interval over problems in brackets. Unparseable replies count as not correct and are reported separately above.</p>
<div class="wrap"><table><tr><th>Skill</th>{head}</tr>{body}</table></div>
<h2>3. Effect of 4-bit compression</h2><p class="mut">Accuracy change in percentage points (4-bit minus 16-bit), same problems.</p>
<div class="wrap"><table><tr><th>Skill</th>{drop_head}</tr>{drops}</table></div>
<h2>4. Difficulty sweep</h2><p class="mut">Dotted line = {threshold*100:.0f}% threshold, chosen in advance.</p><img alt="Accuracy against difficulty level for each skill" src="data:image/png;base64,{fig}">
<h2>5. Breaking points</h2><p class="mut">First difficulty level where accuracy falls below {threshold*100:.0f}%.</p>
<div class="wrap"><table><tr><th>Skill</th>{bp_head}</tr>{bp_rows}</table></div>
<h2>6. How the models fail</h2><p class="mut">Wrong answers that match a known mistake are labelled automatically by the checker.</p>
<div class="wrap"><table><tr><th>Skill</th><th>Failure label</th><th>Count</th><th>Share of skill's failures</th></tr>{fl_rows}</table></div>{card}
<h2>Not included yet</h2><p class="mut">MCTS probing, grouping of failures into modes with validation on fresh problems, and the wording and missing-information tests are not part of this report yet.</p>
</body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.jsonl")
    ap.add_argument("--out", default="results/dashboard.html")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    page = build_html(load_df(a.results), a.results, a.threshold)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page)
    print("wrote", a.out)
