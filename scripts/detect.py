#!/usr/bin/env python3
"""Run a pretrained YOLO detector on one I24-3D camera video with several inference configs.

Each video frame is decoded once and passed to every config; detections and per-frame GPU
runtime are stored per config. Configs (name -> meaning):

  full<S>               whole 4K frame, letterboxed to imgsz S (e.g. full640, full1280, full1920)
  cm<T>o<O>i<S>[f<F>]   crop-and-merge: overlapping T x T source-pixel tiles with O% overlap over the
                        labelled-region bounding box, each run at imgsz S; plus an optional full-frame
                        pass at imgsz F. Tile detections that touch an interior tile border are dropped
                        (the neighbouring tile sees the whole vehicle), then all boxes are merged with
                        class-agnostic NMS (IoU 0.5). e.g. cm1280o25i640f640
                        Optional suffix r<D>: tile only the far field, i.e. the bounding box of mask
                        pixels whose road point is > D m from the camera pole (from the calibration,
                        not the labels), extended 200 px upward for vehicle height. e.g. cm640o25i640f640r120

Output: outputs/dets/<model>/scene{S}_{cam}_{config}.npz with
  dets [N,7] = frame, x1, y1, x2, y2, conf, cls (4K pixels, COCO class id)
  ms   [F]   = per-frame wall time (ms) for this config: preprocessing + inference + merge, GPU synced

Usage: python scripts/detect.py --scene 1 --configs full640,full1280,cm1280o25i640f640 [--max-frame N]
"""
import argparse, os, re, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i24_tools as T
import datasets as DS

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VEH = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck


def parse_cfg(name):
    m = re.fullmatch(r"full(\d+)", name)
    if m:
        return dict(kind="full", imgsz=int(m[1]))
    m = re.fullmatch(r"cm(\d+)o(\d+)i(\d+)(?:f(\d+))?(?:r(\d+))?", name)
    if m:
        return dict(kind="cm", tile=int(m[1]), overlap=int(m[2]) / 100, imgsz=int(m[3]),
                    full=int(m[4]) if m[4] else None, far=int(m[5]) if m[5] else None)
    raise ValueError(name)


def tile_grid(roi, tile, overlap, W=3840, H=2160):
    """Top-left corners of tiles covering roi = (x1, y1, x2, y2), clipped to a W x H image."""
    x1, y1, x2, y2 = roi
    step = int(tile * (1 - overlap))
    def starts(a, b, lim):
        if b - a <= tile:
            return [max(0, min(a, lim - tile))]
        s = list(range(a, b - tile, step)) + [b - tile]
        return sorted(set(max(0, min(v, lim - tile)) for v in s))
    return [(x, y) for y in starts(y1, y2, H) for x in starts(x1, x2, W)]


def far_roi(ds, mask, dmin, up=None):
    """Bounding box (pixels) of mask pixels whose ground point is > dmin metres from the camera, extended
    upward by `up` px (default H/10.8, i.e. 200 px at 4K) so that vehicle bodies above the footprint fit."""
    up = int(round(ds.H / 10.8)) if up is None else up
    ys, xs = np.nonzero(mask[::4, ::4])
    xs, ys = xs * 4, ys * 4
    far = ds.dist(np.c_[xs, ys]) > dmin
    if not far.any():
        raise ValueError("no mask pixels beyond %d m" % dmin)
    return (int(xs[far].min()), max(0, int(ys[far].min()) - up), int(xs[far].max()) + 4, int(ys[far].max()) + 4)


def nms(b, iou=0.5):
    import torch, torchvision
    if len(b) == 0:
        return b
    t = torch.as_tensor(b[:, :4], dtype=torch.float32)
    keep = torchvision.ops.nms(t, torch.as_tensor(b[:, 4], dtype=torch.float32), iou).numpy()
    return b[keep]


class Runner:
    def __init__(self, model, cfg, roi, conf, device, far_roi_fn=None, W=3840, H=2160):
        self.model, self.c, self.conf, self.device, self.W, self.H = model, cfg, conf, device, W, H
        if cfg["kind"] == "cm":
            self.roi = far_roi_fn(cfg["far"]) if cfg["far"] else roi
            self.tiles = tile_grid(self.roi, cfg["tile"], cfg["overlap"], W, H)

    def _pred(self, ims, imgsz):
        r = self.model.predict(ims, imgsz=imgsz, conf=self.conf, classes=VEH, iou=0.6, device=self.device,
                               verbose=False, quantize=16, max_det=300)
        return [np.c_[x.boxes.xyxy.cpu().numpy(), x.boxes.conf.cpu().numpy(), x.boxes.cls.cpu().numpy()] for x in r]

    def __call__(self, im):
        c = self.c
        if c["kind"] == "full":
            return self._pred([im], c["imgsz"])[0]
        T_ = c["tile"]
        crops = [im[y:y + T_, x:x + T_] for x, y in self.tiles]
        outs = []
        for (x, y), d in zip(self.tiles, self._pred(crops, c["imgsz"])):
            if len(d) == 0:
                continue
            # drop boxes touching an interior tile edge (not the image border)
            e = 3
            bad = ((d[:, 0] < e) & (x > 0)) | ((d[:, 1] < e) & (y > 0)) | \
                  ((d[:, 2] > T_ - e) & (x + T_ < self.W)) | ((d[:, 3] > T_ - e) & (y + T_ < self.H))
            d = d[~bad]
            d[:, [0, 2]] += x
            d[:, [1, 3]] += y
            outs.append(d)
        if c["full"]:
            outs.append(self._pred([im], c["full"])[0])
        d = np.concatenate(outs) if outs else np.zeros((0, 6))
        return nms(d, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=None, help="I24-3D scene (or use --ds)")
    ap.add_argument("--cam", default="p1c1")
    ap.add_argument("--ds", default=None, help="dataset spec, e.g. i24:3 or tumtraf:train:south2 (datasets.py)")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--model", default="yolo11l.pt")
    ap.add_argument("--conf", type=float, default=0.05, help="low threshold; eval applies its own")
    ap.add_argument("--max-frame", type=int, default=None,
                    help="default: last labelled frame (+2 on I24 so a label/video offset of up to +2 is covered)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=os.path.join(PROJ, "outputs/dets"))
    a = ap.parse_args()

    import cv2, torch
    from ultralytics import YOLO
    wdir = os.path.join(PROJ, "models")
    os.makedirs(wdir, exist_ok=True)
    model = YOLO(os.path.join(wdir, a.model) if os.path.exists(os.path.join(wdir, a.model)) else a.model)
    if not os.path.exists(os.path.join(wdir, a.model)) and os.path.exists(a.model):
        os.replace(a.model, os.path.join(wdir, a.model))

    ds = DS.get(a.ds, a.scene, a.cam)
    if a.max_frame is not None:
        last = a.max_frame
    else:
        last = ds.n_frames - 1 + (2 if isinstance(ds, DS.I24) else 0)
    mask = ds.mask_full()
    ys, xs = np.nonzero(mask)
    roi = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    if mask.shape != (ds.H, ds.W):
        raise ValueError("mask is %s, expected %s" % (mask.shape, (ds.H, ds.W)))

    names = a.configs.split(",")
    frf = lambda d: far_roi(ds, mask, d)
    runners = {n: Runner(model, parse_cfg(n), roi, a.conf, a.device, frf, ds.W, ds.H) for n in names}
    for n, r in runners.items():
        print(n, parse_cfg(n), ("%d tiles over %s" % (len(r.tiles), r.roi)) if hasattr(r, "tiles") else "", flush=True)
    dets = {n: [] for n in names}
    ms = {n: [] for n in names}

    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    blank = np.zeros((ds.H, ds.W, 3), np.uint8)
    for n in names:           # warm-up (cuDNN autotune, kernel loading from Lustre)
        for _ in range(3):
            runners[n](blank)
    t0 = time.time()
    for f, im in ds.frames(last):
        for n in names:
            sync(); s = time.perf_counter()
            d = runners[n](im)
            sync(); ms[n].append((time.perf_counter() - s) * 1e3)
            if len(d):
                dets[n].append(np.c_[np.full(len(d), f), d])
        if f % 200 == 0:
            print("frame %d/%d  %.1f fps overall  " % (f, last, (f + 1) / (time.time() - t0)) +
                  "  ".join("%s %.0fms" % (n, np.mean(ms[n][-50:])) for n in names), flush=True)

    od = os.path.join(a.out, os.path.splitext(a.model)[0])
    os.makedirs(od, exist_ok=True)
    for n in names:
        D = np.concatenate(dets[n]) if dets[n] else np.zeros((0, 7))
        p = os.path.join(od, "%s_%s.npz" % (ds.key, n))
        r = runners[n]
        np.savez_compressed(p, dets=D.astype(np.float32), ms=np.asarray(ms[n], np.float32),
                            roi=np.asarray(getattr(r, "roi", roi)), ntiles=len(getattr(r, "tiles", [])), conf=a.conf)
        print("%s: %d dets, median %.1f ms/frame -> %s" % (n, len(D), np.median(ms[n]), p))


if __name__ == "__main__":
    main()
