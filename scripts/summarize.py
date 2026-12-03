#!/usr/bin/env python3
"""Collect the evaluation files (outputs/eval/<model>/*.json) into tables and plots.

Output in outputs/results/<model>/:
  summary.csv              one row per dataset and setup: recall, precision, coverage, speed error, runtime
  bins.csv                 one row per dataset, setup and distance bin
  <key>_vs_distance.png    recall, speed error and coverage against distance
  <key>_tradeoff.png       recall in the 4 farthest bins against detector time per frame

Usage: python scripts/summarize.py [--model yolo11l] [--conf 25] [--configs a,b,c] [--oracle]
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# colour palette; each setup always uses the same colour
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BINS_MAIN = ["80-100", "100-120", "120-140", "140-160", "160-180", "180-200", "200-220", "220-240", "240-260"]


def label(c):
    """Return a readable name for a setup. A name ending in 'agn' is the same setup with class-agnostic NMS."""
    if c.endswith("agn"):
        c = c[:-3]
    if c.startswith("full"):
        return "Full image @%s" % c[4:]
    if c == "gt":
        return "Oracle boxes (GT)"
    import re
    m = re.fullmatch(r"cm(\d+)o(\d+)i(\d+)(?:f(\d+))?(?:r(\d+))?", c)
    if m:
        s = "Crop-merge %spx tiles" % m[1]
        if m[5]:
            s += " >%sm" % m[5]
        return s
    return c


def load(model, conf, suffix=""):
    """Load all main evaluation files. The suffix selects a variant, for example '_iou30'. Return the summary and
    per-bin tables.
    """
    rows, bins = [], []
    for p in sorted(glob.glob(os.path.join(PROJ, "outputs/eval", model, "*%s_c%02d.json" % (suffix, conf)))):
        r = json.load(open(p))
        b = r.pop("bins")
        if "key" not in r:
            r["key"] = "scene%d_%s" % (r["scene"], r["cam"])
        if os.path.basename(p) != "%s_%s%s_c%02d.json" % (r["key"], r["config"], suffix, conf):
            continue  # tuning runs carry a tag in the file name
        rows.append(r)
        for x in b:
            x.update(key=r["key"], config=r["config"])
            bins.append(x)
    return pd.DataFrame(rows), pd.DataFrame(bins)


def style(ax):
    """Apply the common plot style: light background, no top and right borders, light grid."""
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def main_bins(B, key):
    """Return the distance bins to plot. I24 uses 80-260 m; the 60-80 m bin is left out because vehicles are cut off
    there.
    """
    if key.startswith("scene"):
        return BINS_MAIN
    bs = list(dict.fromkeys(B[B.key == key].bin))
    return sorted(bs, key=lambda b: int(b.split("-")[0]))


# Fixed colour slot for each full-image setup.
ROLE_SLOT = {"full640": 0, "full1280": 2, "full1920": 3}


def slot(c):
    """Return the colour slot of a setup. Each setup keeps the same colour in every plot."""
    c = c[:-3] if c.endswith("agn") else c
    return ROLE_SLOT.get(c, 1 if c.startswith("cm") else 4)


def series_for(S, configs, key):
    """Return the setups that exist for this dataset. Only the first crop-and-merge variant is kept."""
    have = set(S[S.key == key].config)
    out, cm = [], False
    for c in configs:
        if c in have and not (c.startswith("cm") and cm):
            out.append(c); cm = cm or c.startswith("cm")
    return out


def plot_scene(S, B, configs, out, scene, oracle):
    """Plot recall, speed error and speed coverage against distance for one dataset."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    i24 = scene.startswith("scene")
    # On TUMTraf most vehicles wait at the lights. So we show the speed error of moving vehicles only
    # (>= 10 km/h). On I24 almost all vehicles move, so both numbers are the same.
    mae_k, mae_t = ("mae", "Speed MAE (km/h)") if i24 else ("mae_moving", "Speed MAE, moving vehicles (km/h)")
    panels = [("recall", "Detection recall", (0, 1.02)), (mae_k, mae_t, None), ("coverage", "Speed coverage", (0, 1.02))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), facecolor=SURF)
    bins = main_bins(B, scene)
    xs = np.arange(len(bins))
    for ax, (k, title, yl) in zip(axes, panels):
        style(ax)
        series = series_for(S, configs, scene) + (["gt"] if oracle and k != "recall" else [])
        for c in series:
            i = slot(c)
            d = B[(B.key == scene) & (B.config == c)].set_index("bin").reindex(bins)
            if d[k].isna().all():
                continue
            ok = d.n.fillna(0) >= 100     # hide bins with < 100 labelled boxes
            y = d[k].where(ok)
            if c == "gt":
                ax.plot(xs, y, color=INK2, lw=1.5, ls="--", marker="", label=label(c))
            else:
                ax.plot(xs, y, color=SLOTS[i], lw=2, marker=MARKERS[i], ms=6, label=label(c),
                        markeredgecolor=SURF, markeredgewidth=1)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xticks(xs); ax.set_xticklabels([b.split("-")[0] for b in bins], fontsize=8)
        ax.set_xlabel("Distance from camera %s(m, bin start; 20 m bins)" % ("pole " if i24 else ""), fontsize=8, color=INK2)
        if yl:
            ax.set_ylim(*yl)
        else:
            ax.set_ylim(bottom=0)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 5), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=160, facecolor=SURF)
    plt.close(fig)


def plot_tradeoff(S, B, configs, out, scene):
    """Plot far-range recall against detector time per frame for one dataset."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor=SURF)
    style(ax); ax.grid(axis="x", color=GRID, linewidth=0.8)
    far_bins = main_bins(B, scene)[-4:]
    pts = []
    for c in series_for(S, configs, scene):
        r = S[(S.key == scene) & (S.config == c)]
        b = B[(B.key == scene) & (B.config == c) & B.bin.isin(far_bins)]
        if len(r) and len(b):
            # Far-range recall = recall over the far bins, weighted by the number of labels in each bin.
            pts.append((c, float(r.det_ms_median.iloc[0]), (b.recall * b.n).sum() / b.n.sum()))
    pts.sort(key=lambda p: p[1])
    for k, (c, ms, far) in enumerate(pts):
        i = slot(c)
        ax.scatter(ms, far, s=70, color=SLOTS[i], marker=MARKERS[i], edgecolor=SURF, linewidth=1.5,
                   label=label(c), zorder=3)
        # put labels above and below in turn, so they do not overlap
        ax.annotate(label(c), (ms, far), xytext=(7, 7 if k % 2 == 0 else -13), textcoords="offset points",
                    fontsize=8, color=INK2)
    if pts:
        ax.set_xlim(0, max(p[1] for p in pts) * 1.6)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Detector wall time per frame (ms, median)", fontsize=9, color=INK2)
    ax.set_ylabel("Recall, vehicles >= %s m (last 4 bins)" % far_bins[0].split("-")[0], fontsize=9, color=INK2)
    ax.set_title("Accuracy-runtime trade-off (%s)" % scene, loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(out, dpi=160, facecolor=SURF); plt.close(fig)


def main():
    """Read the options, write the tables, and draw the plots for every dataset."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--conf", type=int, default=25)
    ap.add_argument("--configs", default=None, help="plot order (fixed colour slots); default: all")
    ap.add_argument("--oracle", action="store_true", help="overlay oracle (GT-box) speed floor if evaluated")
    ap.add_argument("--suffix", default="", help="evaluation-file suffix, e.g. _iou30 (outputs get the same suffix)")
    ap.add_argument("--keys", default=None, help="comma-separated dataset keys to plot (default: all)")
    a = ap.parse_args()
    S, B = load(a.model, a.conf, a.suffix)
    if a.oracle:
        so, bo = load("oracle", a.conf)
        S = pd.concat([S, so]); B = pd.concat([B, bo])
    od = os.path.join(PROJ, "outputs/results", a.model)
    os.makedirs(od, exist_ok=True)
    cols = ["key", "config", "recall", "precision", "coverage", "speed_mae", "speed_mae_moving", "speed_bias", "id_switches",
            "det_ms_median", "ntiles", "n_gt", "n_fp", "n_elig"]
    S[[c for c in cols if c in S]].sort_values(["key", "config"]).round(4).to_csv(os.path.join(od, "summary%s.csv" % a.suffix), index=False)
    B.round(4).to_csv(os.path.join(od, "bins%s.csv" % a.suffix), index=False)
    configs = a.configs.split(",") if a.configs else sorted(set(S.config) - {"gt"})
    keys = sorted(set(S[S.config != "gt"].key)) or sorted(S.key.unique())
    if a.keys:
        keys = [k for k in keys if k in a.keys.split(",")]
    for k in keys:
        plot_scene(S, B, configs, os.path.join(od, "%s%s_vs_distance.png" % (k, a.suffix)), k, a.oracle)
        plot_tradeoff(S, B, configs, os.path.join(od, "%s%s_tradeoff.png" % (k, a.suffix)), k)
    print(S[[c for c in cols if c in S]].sort_values(["key", "config"]).round(3).to_string(index=False))
    print("->", od)


if __name__ == "__main__":
    main()
