#!/usr/bin/env python3
"""Make the example images for the report appendix: at least one per experiment, with boxes drawn on the frames.

Colours used in every image:
  green    labelled vehicle that was found (IoU above the threshold)
  red      labelled vehicle that was missed
  blue     detection that matches a label
  magenta  false positive (inside the labelled region)
  grey     ignored detection (outside the labelled region)

Output: report/figures/appendix/*.jpg and *.png
Usage: python scripts/render_appendix.py [--only name,name]   (names are the keys of ALL at the end of this file)
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS
import i24_tools as T
from evaluate import eval_detection, iou_mat

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, "report/figures/appendix")
GREEN, RED, BLUE, MAGENTA, GREY, YELLOW, WHITE, CYAN = (60, 200, 60), (40, 40, 230), (230, 140, 40), (200, 60, 200), \
    (150, 150, 150), (0, 215, 255), (255, 255, 255), (230, 230, 0)


def cv():
    """Import OpenCV only when it is needed and return it."""
    import cv2
    return cv2


def frame(ds, f):
    """Read one frame of a dataset."""
    if isinstance(ds, DS.I24):
        return T.read_frame(os.path.join(T.ROOT, "video/scene%d/%s.mp4" % (ds.scene, ds.cam)), f)
    return next(im for k, im in ds.frames(f) if k == f)


def dets(ds, cfg, model="yolo11l"):
    """Load the saved detections of one setup."""
    return np.load(os.path.join(PROJ, "outputs/dets", model, "%s_%s.npz" % (ds.key, cfg)))["dets"]


def rect(im, b, col, t=3):
    """Draw one box on the image."""
    cv().rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, t)


def text(im, s, xy, col=WHITE, scale=0.9, t=2):
    """Write text on the image with a dark outline, so it is readable on any background."""
    cv().putText(im, s, (int(xy[0]), int(xy[1])), cv().FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 3)
    cv().putText(im, s, (int(xy[0]), int(xy[1])), cv().FONT_HERSHEY_SIMPLEX, scale, col, t)


def title_bar(p, title, h=None):
    """Add a black bar with a title above an image."""
    h = h or max(44, p.shape[0] // 16)
    bar = np.zeros((h, p.shape[1], 3), np.uint8)
    cv().putText(bar, title, (12, int(h * 0.72)), cv().FONT_HERSHEY_SIMPLEX, h / 48, WHITE, 2)
    return np.concatenate([bar, p], 0)


def key_bar(width, items):
    """Make a strip that explains the colours. items is a list of (colour, label)."""
    h = 40
    bar = np.full((h, width, 3), 30, np.uint8)
    x = 12
    for col, lab in items:
        cv().rectangle(bar, (x, 10), (x + 28, 30), col, -1)
        cv().putText(bar, lab, (x + 36, 28), cv().FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
        x += 36 + 11 * len(lab) + 24
    return bar


KEY_EVAL = [(GREEN, "label detected"), (RED, "label missed"), (BLUE, "detection (matched)"),
            (MAGENTA, "false positive"), (GREY, "ignored (outside labelled region)")]


def draw_eval(im, ds, gt_f, d_all, st_all, f, label_dist=True, scale=1.0):
    """Draw the labels (green if found, red if missed) and the detections (coloured by their state) for frame f."""
    for r in gt_f.itertuples():
        if not r.in_mask:
            continue
        c = GREEN if r.tp else RED
        rect(im, (r.x1, r.y1, r.x2, r.y2), c, max(2, int(3 * scale)))
        if label_dist:
            text(im, "%.0f" % r.dist_m, (r.x1, r.y1 - 6), c, 0.8 * scale)
    sel = d_all[:, 0] == f
    for b, s in zip(d_all[sel], st_all[sel]):
        rect(im, b[1:5], BLUE if s == 1 else (MAGENTA if s == 0 else GREY), max(1, int(2 * scale)))
    return im


def evaluated(ds, cfg, iou=0.5, model="yolo11l", conf=0.25):
    """Load the ground truth and one setup's detections, and match them. Return everything needed for drawing."""
    gt = pd.read_csv(ds.gt_path)
    d = dets(ds, cfg, model)
    tp, _, st, _ = eval_detection(gt, d, conf, iou, ds.mask_full(), ds)
    gt = gt.assign(tp=tp)
    return gt, d[d[:, 5] >= conf], st


def save(name, im):
    """Save an image to the appendix folder."""
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    s = min(1.0, 2400 / im.shape[1])
    cv().imwrite(p, cv().resize(im, None, fx=s, fy=s), [cv().IMWRITE_JPEG_QUALITY, 87])
    print("->", p)


def crop_far(ds, g, dmin, pad=0.04):
    """Return a crop box around the labelled vehicles that are at least dmin metres away."""
    gf = g[g.in_mask & (g.dist_m >= dmin)]
    if not len(gf):
        return 0, 0, ds.W, ds.H
    p = int(pad * ds.W)
    return (max(0, int(gf.x1.min()) - p), max(0, int(gf.y1.min()) - p),
            min(ds.W, int(gf.x2.max()) + p), min(ds.H, int(gf.y2.max()) + p))


# --------------------------------------------------------------------------------------------- experiments
def a_setups(f=1442):
    """The same frame with the four inference setups (I24 scene 3)."""
    ds = DS.get("i24:3")
    im0 = frame(ds, f)
    panels = []
    for cfg, name in (("full640agn", "Full image @640"), ("cm960o25i640f640r120", "Crop-and-merge (960 px tiles > 120 m)"),
                      ("full1280agn", "Full image @1280"), ("full1920agn", "Full image @1920")):
        gt, d, st = evaluated(ds, cfg)
        g = gt[gt.frame == f]
        x1, y1, x2, y2 = crop_far(ds, g, 140)
        p = draw_eval(im0.copy(), ds, g, d, st, f)[y1:y2, x1:x2]
        n_in = int(g.in_mask.sum()); n_tp = int((g.in_mask & g.tp).sum())
        panels.append(title_bar(np.ascontiguousarray(p), "%s: %d of %d labelled vehicles found" % (name, n_tp, n_in)))
    w = min(p.shape[1] for p in panels)
    panels = [p[:, :w] for p in panels]
    grid = np.concatenate([np.concatenate(panels[:2], 1), np.concatenate(panels[2:], 1)], 0)
    save("A_setups_scene3_f%d.jpg" % f, np.concatenate([grid, key_bar(grid.shape[1], KEY_EVAL)], 0))


def a_tiles():
    """Where crop-and-merge places its tiles (I24 scene 3 and TUMTraf)."""
    import detect as D
    out = []
    for spec, cfg, f in (("i24:3", "cm960o25i640f640r120", 900), ("tumtraf:train:south2", "cm640o25i640f640r60", 300)):
        ds = DS.get(spec)
        c = D.parse_cfg(cfg)
        mask = ds.mask_full()
        roi = D.far_roi(ds, mask, c["far"])
        tiles = D.tile_grid(roi, c["tile"], c["overlap"], ds.W, ds.H)
        im = frame(ds, f)
        ov = im.copy()
        cnt, _ = cv().findContours((mask > 0).astype(np.uint8), cv().RETR_EXTERNAL, cv().CHAIN_APPROX_SIMPLE)
        cv().drawContours(im, cnt, -1, MAGENTA, max(2, ds.W // 800))
        for k, (x, y) in enumerate(tiles):
            col = (YELLOW, CYAN)[k % 2]
            cv().rectangle(ov, (x, y), (x + c["tile"], y + c["tile"]), col, -1)
        im = cv().addWeighted(ov, 0.18, im, 0.82, 0)
        for k, (x, y) in enumerate(tiles):
            cv().rectangle(im, (x, y), (x + c["tile"], y + c["tile"]), (YELLOW, CYAN)[k % 2], max(2, ds.W // 700))
        rect(im, roi, RED, max(2, ds.W // 600))
        im = cv().resize(im, (1600, int(1600 * ds.H / ds.W)))
        out.append(title_bar(im, "%s: %d tiles of %d px (25%% overlap) over the region beyond %d m (red); labelled region in magenta"
                             % ("I24 scene 3" if spec.startswith("i24") else "TUMTraf", len(tiles), c["tile"], c["far"]), 40))
    w = max(o.shape[1] for o in out)
    save("A_tiles.jpg", np.concatenate([np.pad(o, ((0, 0), (0, w - o.shape[1]), (0, 0))) for o in out], 0))


def a_nms():
    """Per-class NMS keeps two boxes (car and truck) on one vehicle. Class-agnostic NMS keeps one."""
    ds = DS.get("i24:3")
    d0, d1 = dets(ds, "full1280"), dets(ds, "full1280agn")
    d0, d1 = d0[d0[:, 5] >= 0.25], d1[d1[:, 5] >= 0.25]
    best = None
    for f in range(200, 1800, 7):
        a = d0[d0[:, 0] == f]
        if len(a) < 2:
            continue
        M = iou_mat(a[:, 1:5], a[:, 1:5]); np.fill_diagonal(M, 0)
        i, j = np.unravel_index(M.argmax(), M.shape)
        if M[i, j] > 0.75 and a[i, 6] != a[j, 6] and (a[i, 3] - a[i, 1]) > 120:
            best = (f, a[i], a[j]); break
    if best is None:
        print("no duplicate example found"); return
    f, bi, bj = best
    im = frame(ds, f)
    names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    cx, cy = (bi[1] + bi[3]) / 2, (bi[2] + bi[4]) / 2
    s = int(max(bi[3] - bi[1], bi[4] - bi[2]) * 2.2)
    x1, y1 = int(max(0, cx - s)), int(max(0, cy - s * 0.7)); x2, y2 = int(min(ds.W, cx + s)), int(min(ds.H, cy + s * 0.7))
    panels = []
    for D_, name in ((d0, "Per-class NMS (Ultralytics default)"), (d1, "Class-agnostic NMS")):
        p = im.copy()
        for b in D_[D_[:, 0] == f]:
            col = BLUE if b[6] == 2 else (YELLOW if b[6] == 7 else CYAN)
            # car boxes drawn thick, truck boxes thin and inset by 4 px so overlapping duplicates stay visible;
            # car labels above the box, other classes below it
            if b[6] == 2:
                rect(p, b[1:5], col, 6)
                text(p, "%s %.2f" % (names.get(int(b[6]), "?"), b[5]), (b[1], b[2] - 10), col, 0.9)
            else:
                rect(p, (b[1] + 4, b[2] + 4, b[3] - 4, b[4] - 4), col, 2)
                text(p, "%s %.2f" % (names.get(int(b[6]), "?"), b[5]), (b[1], b[4] + 30), col, 0.9)
        p = cv().resize(np.ascontiguousarray(p[y1:y2, x1:x2]), None, fx=2, fy=2)
        panels.append(title_bar(p, name))
    out = np.concatenate(panels, 1)
    save("A_nms_duplicates_scene3_f%d.jpg" % f, np.concatenate([out, key_bar(out.shape[1], [(BLUE, "class car"), (YELLOW, "class truck"), (CYAN, "other class")])], 0))


def a_offset(f=1000):
    """Label frame f drawn on video frame f (no shift) and on video frame f + 1 (the shift we measured)."""
    ds = DS.get("i24:1")
    gt = pd.read_csv(ds.gt_path)
    g = gt[(gt.label_frame == f) & gt.in_mask]
    panels = []
    for vf, name in ((f, "Label frame %d drawn on video frame %d (no shift)" % (f, f)),
                     (f + 1, "Label frame %d drawn on video frame %d (+1, corrected)" % (f, f + 1))):
        im = frame(ds, vf)
        for r in g.itertuples():
            rect(im, (r.x1, r.y1, r.x2, r.y2), GREEN, 3)
        x1, y1, x2, y2 = crop_far(ds, g.assign(in_mask=True), 150, pad=0.01)
        p = cv().resize(np.ascontiguousarray(im[y1:y2, x1:x2]), None, fx=2, fy=2)
        panels.append(title_bar(p, name))
    save("A_label_offset_scene1_f%d.jpg" % f, np.concatenate(panels, 1))


def a_gantry():
    """Vehicles under the overhead sign gantry (140-160 m) are missed more often."""
    ds = DS.get("i24:3")
    gt, d, st = evaluated(ds, "full1920agn")
    g = gt[gt.in_mask & (gt.dist_m >= 140) & (gt.dist_m < 160) & (gt.y2 > 890) & (gt.y1 < 1030)]
    f = int(g[~g.tp].frame.value_counts().index[0])
    im = draw_eval(frame(ds, f), ds, gt[gt.frame == f], d, st, f)
    p = np.ascontiguousarray(im[700:1250, 300:3000])
    save("A_gantry_scene3_f%d.jpg" % f, np.concatenate([title_bar(p, "I24 scene 3, frame %d, Full image @1920: the sign gantry crosses the 140-160 m band" % f),
                                                       key_bar(p.shape[1], KEY_EVAL)], 0))


def a_snow():
    """Heavy snow (I24 scene 2): in some stretches the detector finds few vehicles."""
    ds = DS.get("i24:2")
    gt, d, st = evaluated(ds, "full1280agn")
    g = gt[gt.in_mask & (gt.frame >= 750) & (gt.frame < 900)]
    f = int(g.groupby("frame").tp.mean().idxmin())
    im = draw_eval(frame(ds, f), ds, gt[gt.frame == f], d, st, f)
    im = cv().resize(im, (1920, 1080))
    save("A_snow_scene2_f%d.jpg" % f, np.concatenate([title_bar(im, "I24 scene 2 (heavy snow), frame %d, Full image @1280" % f, 44),
                                                     key_bar(1920, KEY_EVAL)], 0))


def a_tumtraf_iou(f=300):
    """TUMTraf: boxes made from the lidar labels are larger than the visible vehicle. The IoU with the detection is
    printed.
    """
    ds = DS.get("tumtraf:train:south2")
    gt = pd.read_csv(ds.gt_path)
    g = gt[(gt.frame == f) & gt.in_mask]
    d = dets(ds, "full1280agn"); d = d[(d[:, 0] == f) & (d[:, 5] >= 0.25)]
    im = frame(ds, f)
    M = iou_mat(g[["x1", "y1", "x2", "y2"]].values, d[:, 1:5]) if len(d) else np.zeros((len(g), 0))
    for k, r in enumerate(g.itertuples()):
        best = M[k].max() if M.shape[1] else 0
        col = GREEN if best >= 0.5 else (YELLOW if best >= 0.3 else RED)
        rect(im, (r.x1, r.y1, r.x2, r.y2), col, 3)
        text(im, "IoU %.2f" % best, (r.x1, r.y2 + 26), col, 0.75)
    for b in d:
        rect(im, b[1:5], BLUE, 2)
    p = np.ascontiguousarray(im[150:750])
    save("A_tumtraf_iou_f%d.jpg" % f, np.concatenate([
        title_bar(p, "TUMTraf frame %d: label boxes (from lidar) vs detections, with each label's best IoU" % f),
        key_bar(p.shape[1], [(GREEN, "IoU >= 0.5 (match at both)"), (YELLOW, "0.3-0.5 (match only at 0.3)"),
                             (RED, "IoU < 0.3"), (BLUE, "detection")])], 0))


def a_speed(f=1442):
    """Tracks with their estimated speed and the reference speed (I24 scene 3, crop-and-merge)."""
    ds = DS.get("i24:3")
    o = pd.read_csv(os.path.join(PROJ, "outputs/eval/yolo11l/obs/scene3_p1c1_cm960o25i640f640r120_c25.csv.gz"))
    tr = pd.read_csv(os.path.join(PROJ, "outputs/tracks/yolo11l/scene3_p1c1_cm960o25i640f640r120.csv.gz"))
    g = o[(o.frame == f)].merge(tr[tr.frame == f][["tid", "x1", "y1", "x2", "y2"]], on="tid", suffixes=("_gt", ""), how="left")
    im = frame(ds, f)
    for r in g.itertuples():
        if r.tid < 0 or not np.isfinite(r.v_est):
            rect(im, (r.x1_gt, r.y1_gt, r.x2_gt, r.y2_gt), RED, 2); continue
        e = r.v_est - r.v_ref_kmh
        col = GREEN if abs(e) < 3 else (YELLOW if abs(e) < 6 else RED)
        rect(im, (r.x1, r.y1, r.x2, r.y2), col, 3)
        cv().circle(im, (int((r.x1 + r.x2) / 2), int(r.y2)), 6, WHITE, -1)
        text(im, "#%d %.0f/%.0f" % (r.tid, r.v_est, r.v_ref_kmh), (r.x1, r.y1 - 8), col, 0.75)
    gg = o[o.frame == f]
    x1, y1, x2, y2 = crop_far(ds, gg.assign(in_mask=True), 80)
    p = np.ascontiguousarray(im[y1:y2, x1:x2])
    save("A_speed_scene3_f%d.jpg" % f, np.concatenate([
        title_bar(p, "Scene 3, frame %d: track id, estimated/reference km/h; dot = road point" % f),
        key_bar(p.shape[1], [(GREEN, "error < 3 km/h"), (YELLOW, "3-6 km/h"), (RED, "> 6 km/h or no speed / not tracked")])], 0))


def a_point(f=1442):
    """Bottom-centre or box centre: which point of the box is mapped to the road."""
    ds = DS.get("i24:3")
    gt = pd.read_csv(ds.gt_path)
    g = gt[(gt.frame == f) & gt.in_mask & (gt.dist_m < 170)]
    d = dets(ds, "cm960o25i640f640r120"); d = d[(d[:, 0] == f) & (d[:, 5] >= 0.25)]
    im = frame(ds, f)
    for b in d:
        rect(im, b[1:5], BLUE, 2)
        u = (b[1] + b[3]) / 2
        cv().circle(im, (int(u), int(b[4])), 9, GREEN, -1)
        cv().circle(im, (int(u), int((b[2] + b[4]) / 2)), 9, RED, -1)
    for r in g.itertuples():
        cv().drawMarker(im, (int(r.bx), int(r.by)), YELLOW, cv().MARKER_CROSS, 26, 4)
    x1, y1, x2, y2 = crop_far(ds, g, 0)
    p = np.ascontiguousarray(im[y1:y2, x1:x2])
    save("A_point_choice_scene3_f%d.jpg" % f, np.concatenate([
        title_bar(p, "Which box point goes onto the road? (I24 scene 3, frame %d)" % f),
        key_bar(p.shape[1], [(GREEN, "bottom-centre (used)"), (RED, "box centre (ablation)"),
                             (YELLOW, "true footprint centre (label)"), (BLUE, "detection")])], 0))


def a_seq5():
    """TUMTraf sequence 5: the labels jitter, so the oracle's speed is noisier than the detector's (one vehicle)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from summarize import SLOTS, INK, INK2, SURF, style
    K = "tumtraf_train_south2"
    o = pd.read_csv(os.path.join(PROJ, "outputs/eval/oracle/obs/%s_gt_iou30_c25.csv.gz" % K))
    dd = pd.read_csv(os.path.join(PROJ, "outputs/eval/yolo11l/obs/%s_full1280agn_iou30_c25.csv.gz" % K))
    gt = pd.read_csv(os.path.join(PROJ, "outputs/gt/%s_gt.csv.gz" % K))[["frame", "id", "t", "seq"]]
    vid = 198
    a = o[o.id == vid].merge(gt, on=["frame", "id"]).sort_values("t")
    b = dd[dd.id == vid].merge(gt, on=["frame", "id"]).sort_values("t")
    t0 = a.t.min()
    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=SURF); style(ax)
    ax.plot(a.t - t0, a.v_ref_kmh, color=INK, lw=2, label="Reference (labels, 1 s fit)")
    ax.plot(a.t - t0, a.v_est, color=SLOTS[4], lw=2, marker="o", ms=4, label="Oracle boxes")
    ax.plot(b.t - t0, b.v_est, color=SLOTS[2], lw=2, marker="^", ms=4, label="Full image @1280 (detector)")
    ax.set_xlabel("Time (s)", fontsize=9, color=INK2); ax.set_ylabel("Speed (km/h)", fontsize=9, color=INK2)
    ax.set_title("TUMTraf sequence 5, vehicle %d (60-80 m): speed over time" % vid, loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8)
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "A_tumtraf_seq5_vehicle%d.png" % vid), dpi=160, facecolor=SURF)
    print("->", os.path.join(OUT, "A_tumtraf_seq5_vehicle%d.png" % vid))


def a_gt_check():
    """Ground-truth 2D boxes made from the 3D labels, with the outline of the labelled region."""
    cv2 = cv()
    for src, name in (("outputs/gt_check/scene3_f900_far.jpg", "A_gt_boxes_i24_scene3.jpg"),
                      ("outputs/calib_check/train_f400_s110_camera_basler_south2_8mm.jpg", "A_gt_boxes_tumtraf_3d.jpg")):
        im = cv2.imread(os.path.join(PROJ, src))
        if im is not None:
            save(name, im)


def a_lighting(frames=None, cfg="full1280agn", shift=0.5):
    """TUMTraf day, dusk and night (full image @1280, IoU 0.3): one frame per condition."""
    ds = DS.get("tumtraf:train:south2")
    gt0 = pd.read_csv(ds.gt_path)
    gs = pd.read_csv(ds.gt_path.replace("_gt.csv.gz", "_gt_ts%g.csv.gz" % shift))
    gs["in_mask"] = gt0.in_mask.values
    if frames is None:   # frame with the most evaluated labels in the middle of recordings 3 (day), 7 (dusk), 9 (night)
        frames = []
        for s_ in (3, 7, 9):
            g = gt0[(gt0.seq == s_) & gt0.in_mask & (gt0.dist_m < 100)]
            fs = np.sort(g.frame.unique()); mid = fs[len(fs) // 4: 3 * len(fs) // 4]
            frames.append(int(g[g.frame.isin(mid)].groupby("frame").size().idxmax()))
    d = dets(ds, cfg)
    mask = ds.mask_full()
    panels = []
    for f, cond, G in ((frames[0], "day", gt0), (frames[1], "dusk", gt0), (frames[2], "night, labels as provided", gt0),
                       (frames[2], "night, labels moved +%g s" % shift, gs)):
        g = G[G.frame == f].copy()
        g.loc[g.dist_m >= 100, "in_mask"] = False      # conclusions stop at 100 m
        tp, _, st, _ = eval_detection(g, d[d[:, 0] == f], 0.25, 0.3, mask, ds)
        g["tp"] = tp
        df = d[(d[:, 0] == f) & (d[:, 5] >= 0.25)]
        p = draw_eval(frame(ds, f), ds, g, df, st, f, scale=0.8)
        n_in = int(g.in_mask.sum()); n_tp = int((g.in_mask & g.tp).sum())
        panels.append(title_bar(np.ascontiguousarray(p), "%s (recording %d): %d of %d labelled vehicles found"
                                % (cond, gt0[gt0.frame == f].seq.iloc[0], n_tp, n_in)))
    grid = np.concatenate([np.concatenate(panels[:2], 1), np.concatenate(panels[2:], 1)], 0)
    save("A_day_dusk_night_tumtraf.jpg", np.concatenate([grid, key_bar(grid.shape[1], KEY_EVAL)], 0))


# Name of each figure -> the function that draws it. Use these names with --only.
ALL = dict(setups=a_setups, tiles=a_tiles, nms=a_nms, offset=a_offset, gantry=a_gantry, snow=a_snow,
           tumtraf_iou=a_tumtraf_iou, speed=a_speed, point=a_point, seq5=a_seq5, gt=a_gt_check,
           lighting=a_lighting)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    for n, fn in ALL.items():
        if a.only and n not in a.only.split(","):
            continue
        try:
            fn()
        except Exception as e:      # if one figure fails, report it and go on with the others
            print("FAILED", n, type(e).__name__, e)
