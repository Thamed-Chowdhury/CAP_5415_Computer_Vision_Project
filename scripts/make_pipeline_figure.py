#!/usr/bin/env python3
"""Draw the overall pipeline figure for the report (report/figures/fig0_pipeline.{pdf,png}).

Every panel is built from real project data (I24-3D scene 3, video frame 1442, setup Full image @1920):

  (1) input      three video frames as a film strip
  (2) detection  the full-image setup and the crop-and-merge tile layout (tiles from detect.tile_grid)
  (3) NMS        per-class vs class-agnostic duplicate removal (crop of the appendix NMS figure)
  (4) tracking   ByteTrack boxes, IDs and the last 1 s of each track's bottom-centre trail
  (5) road       the same tracks in road coordinates (bird's-eye view, metres)
  (6) speed      one track's road positions inside the +-0.5 s window and the fitted line
  bottom row     ground truth (projected 3D labels), the oracle path, the reference speed, and the
                 distance-binned evaluation (recall vs distance from outputs/results/yolo11l/bins.csv)

Usage: python scripts/make_pipeline_figure.py
Requires: the scene-3 video, outputs/tracks/yolo11l/scene3_p1c1_full1920agn.csv.gz, bins.csv and the
appendix images in report/figures/appendix/.
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "scripts"))
import i24_tools as T          # noqa: E402  (video access)
from detect import tile_grid   # noqa: E402  (same tile layout as the experiments)

OUT = os.path.join(PROJ, "report", "figures", "fig0_pipeline")
FRAME = 1442                    # video frame used for every image panel
CFG = "full1920agn"             # setup whose tracks are drawn
FAR_ROI = (628, 160, 3216, 1276)  # scene-3 far-field region (> 120 m) used by crop-and-merge on the H100 run

plt.rcParams.update({"font.family": "FreeSans", "font.size": 6.5, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5})

# stage colours (light fill for the header, strong for accents)
C = dict(inp=("#e3edf7", "#2f6fae"), det=("#fde8d0", "#d9731a"), nms=("#f3e1ef", "#a64a8c"),
         trk=("#dff1e0", "#2e8b46"), road=("#e6e2f4", "#5b4ba6"), spd=("#fff3c4", "#b38600"),
         gt=("#eeeeee", "#555555"), ev=("#dcefef", "#1f7f7f"))

# Figure canvas: 7.0 x 3.45 in; a background axis in 0.1-inch units makes layout arithmetic easy.
FW, FH = 7.0, 3.45
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, FW * 10); bg.set_ylim(0, FH * 10); bg.axis("off")


def ax_at(x, y, w, h):
    """New axis at background coordinates (x, y, w, h) in 0.1-inch units, with no frame or ticks."""
    a = fig.add_axes([x / (FW * 10), y / (FH * 10), w / (FW * 10), h / (FH * 10)])
    a.set_xticks([]); a.set_yticks([])
    return a


def show(a, im_bgr, edge="#333333"):
    """Show a BGR image on axis a with a thin border."""
    a.imshow(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB), interpolation="lanczos")
    for s in a.spines.values():
        s.set_edgecolor(edge); s.set_linewidth(0.6)


def crop_aspect(im, x0, y0, w, aspect):
    """Crop width w starting at (x0, y0) with the given width/height aspect ratio."""
    h = int(round(w / aspect))
    return im[y0:y0 + h, x0:x0 + w]


def stage(x, w, key, num, title):
    """Coloured header bar with a numbered circle and the stage title."""
    fill, strong = C[key]
    bg.add_patch(FancyBboxPatch((x, 30.6), w, 2.9, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=fill, ec=strong, lw=0.6))
    bg.add_patch(plt.Circle((x + 1.5, 32.05), 0.95, fc=strong, ec="none"))
    bg.text(x + 1.5, 32.0, str(num), color="white", ha="center", va="center", fontsize=6.5, weight="bold")
    bg.text(x + 2.9, 32.05, title, ha="left", va="center", fontsize=7, weight="bold", color="#222222")


def caption(x, w, y, lines):
    """Centered caption lines under a stage."""
    bg.text(x + w / 2, y, "\n".join(lines), ha="center", va="top", fontsize=6, color="#333333", linespacing=1.25)


def arrow(x0, y0, x1, y1, color="#333333", ls="-", lw=0.9, rad=0.0):
    """Draw an arrow from (x0, y0) to (x1, y1) on the background axis."""
    bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color,
                                 lw=lw, linestyle=ls, connectionstyle="arc3,rad=%g" % rad, shrinkA=0, shrinkB=0))


def main():
    """Build all seven panels of the figure and save it as PDF and PNG."""
    vid = os.path.join(T.ROOT, "video/scene3/p1c1.mp4")
    im = T.read_frame(vid, FRAME)
    H, W = im.shape[:2]
    tr = pd.read_csv(os.path.join(PROJ, "outputs/tracks/yolo11l/scene3_p1c1_%s.csv.gz" % CFG))

    # Six stages along the top row; x positions in 0.1-inch units
    w, gap = 10.3, 1.64
    xs = [0.3 + i * (w + gap) for i in range(6)]
    ty, th = 17.6, 12.2                   # thumbnail band (y from 17.6 to 29.8)
    names = [("inp", "Input video"), ("det", "Detection"), ("nms", "Duplicates"),
             ("trk", "Tracking"), ("road", "Image → road"), ("spd", "Speed")]
    for i, (k, t) in enumerate(names):
        stage(xs[i], w, k, i + 1, t)
    for i in range(5):                    # main data-flow arrows between stages
        arrow(xs[i] + w + 0.15, ty + th / 2, xs[i + 1] - 0.15, ty + th / 2)

    # (1) Input: film strip of three frames (back to front), 4K at 30 fps
    small = [cv2.resize(T.read_frame(vid, f), (480, 270), interpolation=cv2.INTER_AREA) for f in (FRAME - 60, FRAME - 30)]
    fw_, fh_ = 8.3, 8.3 * 9 / 16
    for j, fim in enumerate(small + [cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)]):
        a = ax_at(xs[0] + 0.1 + j * 0.95, ty + 6.4 - j * 2.15, fw_, fh_)
        show(a, fim)
    caption(xs[0], w, 16.8, ["4K (3840×2160), 30 fps", "fixed roadside camera"])

    # (2) Detection: full image (top) and crop-and-merge tiles (bottom)
    tw = 8.2; thh = tw * 9 / 16
    a = ax_at(xs[1] + (w - tw) / 2, ty + th - thh - 1.05, tw, thh)
    full = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
    sel = tr[tr.frame == FRAME]
    for r in sel.itertuples():           # detected boxes, scaled to the thumbnail
        s = 640 / W
        cv2.rectangle(full, (int(r.x1 * s), int(r.y1 * s)), (int(r.x2 * s), int(r.y2 * s)), (26, 115, 217), 2)
    show(a, full)
    bg.text(xs[1] + w / 2, ty + th - 0.45, "full image @640/1280/1920", ha="center", va="center", fontsize=5.6,
            weight="bold", color=C["det"][1])
    a = ax_at(xs[1] + (w - tw) / 2, ty + 0.05, tw, thh)
    tiles = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
    show(a, tiles)
    s = 640 / W
    x1, y1, x2, y2 = FAR_ROI
    a.add_patch(Rectangle((x1 * s, y1 * s), (x2 - x1) * s, (y2 - y1) * s, fill=False, ec="#e02020", lw=0.9))
    for (tx, ty_) in tile_grid(FAR_ROI, 960, 0.25, W, H):
        a.add_patch(Rectangle((tx * s, ty_ * s), 960 * s, 960 * s, fill=True, fc=(0.2, 0.8, 0.9, 0.12),
                              ec="#22c0d8", lw=0.6))
    bg.text(xs[1] + w / 2, ty + thh + 0.75, "or crop-and-merge (8 tiles)", ha="center", va="center", fontsize=5.6,
            weight="bold", color=C["det"][1])
    caption(xs[1], w, 16.8, ["YOLO11-l (COCO, frozen)", "vehicle classes, conf 0.25"])

    # (3) Duplicate removal: per-class NMS (top) vs class-agnostic (bottom), crops of the appendix figure
    nms = cv2.imread(os.path.join(PROJ, "report/figures/appendix/A_nms_duplicates_scene3_f200.jpg"))
    cw = 600
    before = crop_aspect(nms, 330, 305, cw, 1.75)
    after = crop_aspect(nms, 1200 + 330, 305, cw, 1.75)
    nw = 8.2; nh = nw / 1.75
    a = ax_at(xs[2] + (w - nw) / 2, ty + th - nh - 1.05, nw, nh); show(a, before)
    bg.text(xs[2] + w / 2, ty + th - 0.45, "per-class: car + truck kept", ha="center", va="center", fontsize=5.6,
            weight="bold", color=C["nms"][1])
    a = ax_at(xs[2] + (w - nw) / 2, ty + 0.05, nw, nh); show(a, after)
    bg.text(xs[2] + w / 2, ty + nh + 0.75, "class-agnostic: one box", ha="center", va="center", fontsize=5.6,
            weight="bold", color=C["nms"][1])
    caption(xs[2], w, 16.8, ["class-agnostic NMS", "(IoU 0.5): one box per vehicle"])

    # (4) Tracking: boxes, IDs and 1 s bottom-centre trails on a crop of the frame
    cx0, cy0, cwid = 1700, 760, 1240
    asp = w / th
    crop = crop_aspect(im, cx0, cy0, cwid, asp).copy()
    chh = crop.shape[0]
    hist = tr[(tr.frame > FRAME - 30) & (tr.frame <= FRAME)]
    pal = [(66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53), (171, 71, 188), (0, 172, 193), (255, 112, 67)]
    for k, (tid, g) in enumerate(hist.groupby("tid")):
        g = g.sort_values("frame")
        last = g[g.frame == FRAME]
        if last.empty:
            continue
        col = pal[k % len(pal)][::-1]
        pts = np.c_[(g.x1 + g.x2) / 2 - cx0, g.y2 - cy0].astype(int)
        cv2.polylines(crop, [pts], False, col, 7)
        r = last.iloc[0]
        p1, p2 = (int(r.x1 - cx0), int(r.y1 - cy0)), (int(r.x2 - cx0), int(r.y2 - cy0))
        if p2[0] < 0 or p1[0] > cwid or p2[1] < 0 or p1[1] > chh:
            continue
        cv2.rectangle(crop, p1, p2, col, 7)
        if p2[1] - p1[1] > 110:          # label only boxes large enough to read at print size
            org = (max(p1[0], 4), max(p1[1] - 14, 60))
            cv2.putText(crop, "ID %d" % (tid % 1000), org, cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255, 255, 255), 14)
            cv2.putText(crop, "ID %d" % (tid % 1000), org, cv2.FONT_HERSHEY_SIMPLEX, 2.4, col, 6)
    a = ax_at(xs[3], ty, w, th); show(a, crop)
    caption(xs[3], w, 16.8, ["ByteTrack: IDs over time", "(lines: last 1 s of each track)"])

    # (5) Image -> road: bird's-eye view of the same tracks (bottom-centre mapped by the homography)
    a = ax_at(xs[4] + 2.9, ty + 1.6, w - 3.0, th - 1.8)
    a.set_facecolor("#f4f4f2")
    for k, (tid, g) in enumerate(hist.groupby("tid")):
        g = g.sort_values("frame")
        if (g.frame == FRAME).any():
            col = np.array(pal[k % len(pal)]) / 255
            a.plot(g.rx, g.ry, color=col, lw=1.0)
            a.plot(g.rx.iloc[-1], g.ry.iloc[-1], "o", ms=2.2, color=col)
    a.set_xlim(-220, 160); a.set_ylim(0, 46)
    a.set_xticks([-200, 0, 150]); a.set_yticks([0, 20, 40])
    a.set_xlabel("along road (m)", fontsize=5.5, labelpad=1); a.set_ylabel("across (m)", fontsize=5.5, labelpad=1)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    caption(xs[4], w, 16.8, ["bottom-centre → road plane", "(calibrated homography)"])

    # (6) Speed: one track's positions inside the +-0.5 s window and the fitted line
    cand = hist[hist.frame == FRAME].dropna(subset=["v_kmh"])
    tid = cand.iloc[(cand.v_kmh - 95).abs().argsort().iloc[0]].tid   # a free-flowing vehicle
    g = tr[(tr.tid == tid) & (tr.frame.between(FRAME - 15, FRAME + 15))].sort_values("frame")
    t0 = g.t[g.frame == FRAME].iloc[0]
    tt, xx = g.t.values - t0, g.rx.values - g.rx[g.frame == FRAME].iloc[0]
    slope, icpt = np.polyfit(tt, xx, 1)
    a = ax_at(xs[5] + 3.1, ty + 1.6, w - 3.7, th - 1.8)
    a.set_facecolor("#f4f4f2")
    a.axvspan(-0.5, 0.5, color=C["spd"][0], zorder=0)
    a.plot(tt, xx, "o", ms=1.6, color="#333333", zorder=2)
    a.plot([-0.55, 0.55], [icpt - 0.55 * slope, icpt + 0.55 * slope], color=C["spd"][1], lw=1.2, zorder=3)
    a.text(0.96, 0.05, "slope =\n%.0f km/h" % (abs(slope) * 3.6), transform=a.transAxes, fontsize=5.8,
           va="bottom", ha="right", weight="bold", color="#5a4400", linespacing=1.1)
    a.set_xlim(-0.6, 0.6); a.set_xticks([-0.5, 0, 0.5]); a.set_yticks([-10, 0, 10])
    a.set_xlabel("time (s)", fontsize=5.5, labelpad=1); a.set_ylabel("position (m)", fontsize=5.5, labelpad=1)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    caption(xs[5], w, 16.8, ["speed = slope of a line", "fit over a 1 s window"])

    # ---- bottom row: ground truth, oracle, reference speed, evaluation ----
    gy, gh = 1.0, 10.6
    # ground-truth box
    gx, gw = 0.3, 22.0
    bg.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=C["gt"][0], ec=C["gt"][1], lw=0.6))
    bg.text(gx + 0.8, gy + gh - 1.0, "Ground truth: 3D labels (I24-3D, TUMTraf-V2X)", fontsize=6.5,
            weight="bold", va="center")
    gti = cv2.imread(os.path.join(PROJ, "report/figures/appendix/A_gt_boxes_i24_scene3.jpg"))
    gti = crop_aspect(gti, 0, 0, gti.shape[1], 1.95)
    a = ax_at(gx + 0.8, gy + 0.6, 15.2, 15.2 / 1.95); show(a, gti)
    bg.text(gx + 16.5, gy + 6.6, "projected\n2D boxes,\ndistance,\nroad position", fontsize=5.6, va="center",
            linespacing=1.2, color="#333333")

    # oracle path: label boxes replace detections and enter the tracker
    ox = xs[3] + w / 2
    oy = gy + gh - 2.6
    bg.plot([gx + gw, ox], [oy, oy], color="#555555", lw=0.9, ls=(0, (3, 2)))
    bg.add_patch(FancyArrowPatch((ox, oy), (ox, 14.0), arrowstyle="-|>", mutation_scale=7, color="#555555",
                                 lw=0.9, linestyle=(0, (3, 2)), shrinkA=0, shrinkB=0))
    bg.text(gx + gw + 0.6, oy + 0.5, "oracle: label boxes", fontsize=5.6, color="#444444", style="italic",
            va="bottom")
    bg.text(gx + gw + 0.6, oy - 0.5, "replace detections", fontsize=5.6, color="#444444", style="italic", va="top")

    # reference speed box
    rx_, rw_ = 25.0, 10.4
    bg.add_patch(FancyBboxPatch((rx_, gy + 1.2), rw_, 4.4, boxstyle="round,pad=0,rounding_size=0.5",
                                fc="white", ec=C["gt"][1], lw=0.6))
    bg.text(rx_ + rw_ / 2, gy + 3.4, "reference speed\n(1 s fit on labels)", ha="center", va="center", fontsize=5.8,
            linespacing=1.2)
    arrow(gx + gw + 0.1, gy + 3.4, rx_ - 0.1, gy + 3.4, color="#555555")

    # evaluation box
    ex = ox + 3.2
    ew = FW * 10 - ex - 0.3
    bg.add_patch(FancyBboxPatch((ex, gy), ew, gh, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=C["ev"][0], ec=C["ev"][1], lw=0.6))
    bg.add_patch(plt.Circle((ex + 1.5, gy + gh - 1.1), 0.95, fc=C["ev"][1], ec="none"))
    bg.text(ex + 1.5, gy + gh - 1.15, "7", color="white", ha="center", va="center", fontsize=6.5, weight="bold")
    bg.text(ex + 2.9, gy + gh - 1.1, "Evaluation, 20 m bins", fontsize=7, weight="bold", va="center")
    bg.text(ex + 0.9, gy + gh - 2.7,
            "recall, precision\n(IoU ≥ 0.5)\n\nID switches\n\nspeed MAE on\nshared vehicles,\ncoverage",
            fontsize=5.6, va="top", linespacing=1.2, color="#222222")
    arrow(rx_ + rw_ + 0.1, gy + 3.4, ex - 0.1, gy + 3.4, color="#555555")
    arrow(xs[5] + w / 2, 14.0, xs[5] + w / 2, gy + gh + 0.1)       # estimated speed -> evaluation
    bg.text(xs[5] + w / 2 + 0.5, 12.9, "estimated\nspeed", fontsize=5.6, va="center", linespacing=1.1)

    # mini result chart: recall vs distance on the held-out scene
    b = pd.read_csv(os.path.join(PROJ, "outputs/results/yolo11l/bins.csv"))
    b = b[(b.key == "scene3_p1c1") & (b.bin != "60-80")]
    b = b.assign(c=b.bin.str.split("-").str[0].astype(int) + 10)
    a = fig.add_axes([(ex + 11.0) / (FW * 10), (gy + 2.7) / (FH * 10), (ew - 11.8) / (FW * 10), (gh - 5.3) / (FH * 10)])
    for cfg, lab, col, ls in [("full640agn", "full @640", "#d9731a", "-"), ("cm960o25i640f640r120", "crop-and-merge", "#2f6fae", "-"),
                              ("full1920agn", "full @1920", "#2e8b46", "--")]:
        d = b[b.config == cfg].sort_values("c")
        a.plot(d.c, d.recall, ls, color=col, lw=1.1, marker="o", ms=1.8, label=lab)
    a.set_ylim(0, 1.05); a.set_xlim(85, 255); a.set_xticks([100, 150, 200, 250]); a.set_yticks([0, 0.5, 1])
    a.set_xlabel("distance (m)", fontsize=5.5, labelpad=1); a.set_ylabel("recall", fontsize=5.5, labelpad=1)
    a.set_title("recall, I24 scene 3 (test)", fontsize=5.8, pad=2)
    a.legend(fontsize=4.9, frameon=False, loc="lower left", handlelength=1.4, borderaxespad=0.1, labelspacing=0.12)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.set_facecolor("white")

    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=300)
    print("wrote", OUT + ".pdf/.png")


if __name__ == "__main__":
    main()
