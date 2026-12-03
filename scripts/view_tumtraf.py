#!/usr/bin/env python3
"""Look at TUMTraf-V2X labels from the command line. Uses only the Python standard library.

One label file is one frame (10 frames per second). Each object in the file is one row.
  python3 view_tumtraf.py summary                  # splits, frames, objects and classes
  python3 view_tumtraf.py frames train             # list the frames of a split
  python3 view_tumtraf.py frame train 0            # objects in frame 0, and the paths of its images
  python3 view_tumtraf.py track train <id-prefix>  # follow one object over time
  python3 view_tumtraf.py export out.csv           # write every object in train and val to one CSV file

Positions are in metres in the frame of the south lidar. 'dist_m' is the distance from that lidar,
NOT from a camera. Distances from a camera need the calibration.
"""
import csv, glob, json, math, os, sys
from collections import Counter

ROOT = os.environ.get("TUMTRAF_ROOT",
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tumtraf_v2x"))
LABEL_DIR = "labels_point_clouds/s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered"
FIELDS = ["split", "frame_idx", "timestamp", "track_id", "class", "x", "y", "z",
          "yaw_deg", "length", "width", "height", "dist_m", "num_points",
          "occlusion_level", "label_file"]


def label_files(split):
    """Return the label files of a split in time order."""
    return sorted(glob.glob(os.path.join(ROOT, split, LABEL_DIR, "*.json")))


def load_frame(path):
    """Load one label file and return its frame."""
    ol = json.load(open(path))["openlabel"]
    return next(iter(ol["frames"].values()))


def attr(cub, kind, name):
    """Return one attribute of a box (for example the number of lidar points), or '' if it is missing."""
    for a in cub.get("attributes", {}).get(kind, []):
        if a["name"] == name:
            return a["val"]
    return ""


def rows(split, idx, path):
    """Yield one row (a dictionary) per object in a label file."""
    F = load_frame(path)
    ts = F["frame_properties"]["timestamp"]
    for oid, o in F["objects"].items():
        od = o["object_data"]
        x, y, z, qx, qy, qz, qw, l, w, h = od["cuboid"]["val"]
        # Heading angle of the box, from its rotation (quaternion).
        yaw = math.degrees(math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        yield {"split": split, "frame_idx": idx, "timestamp": "%.3f" % ts,
               "track_id": oid, "class": od["type"],
               "x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
               "yaw_deg": round(yaw, 1), "length": round(l, 2), "width": round(w, 2),
               "height": round(h, 2), "dist_m": round(math.hypot(x, y), 1),
               "num_points": attr(od["cuboid"], "num", "num_points"),
               "occlusion_level": attr(od["cuboid"], "text", "occlusion_level"),
               "label_file": os.path.basename(path)}


def table(rs, cols):
    """Print rows as a simple aligned table."""
    widths = [max(len(c), *(len(str(r[c])) for r in rs)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rs:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))


def main(a):
    """Run the command given on the command line. See the top of this file."""
    cmd = a[0] if a else "summary"
    if cmd == "summary":
        for sp in ["train", "val", "test"]:
            fs = label_files(sp)
            cls = Counter(r["class"] for i, f in enumerate(fs) for r in rows(sp, i, f))
            print("%-5s %4d frames %6d objects  %s" % (sp, len(fs), sum(cls.values()),
                                                         dict(cls.most_common())))
        print("(test labels are withheld by the benchmark: frames have 0 objects)")
    elif cmd == "frames":
        for i, f in enumerate(label_files(a[1])):
            F = load_frame(f)
            print(i, "%.3f" % F["frame_properties"]["timestamp"], len(F["objects"]), "objects")
    elif cmd == "frame":
        sp, i = a[1], int(a[2])
        f = label_files(sp)[i]
        rs = sorted(rows(sp, i, f), key=lambda r: r["dist_m"])
        print("label:", f)
        for img in load_frame(f)["frame_properties"]["image_file_names"]:
            cam = img.split("_", 2)[2][:-4]
            print("image:", os.path.join(ROOT, sp, "images", cam, img))
        rs = [dict(r, track_id=r["track_id"][:8]) for r in rs]
        table(rs, ["track_id", "class", "dist_m", "x", "y", "yaw_deg",
                   "length", "width", "height", "num_points"])
    elif cmd == "track":
        sp, pre = a[1], a[2]
        rs = [r for i, f in enumerate(label_files(sp)) for r in rows(sp, i, f)
              if r["track_id"].startswith(pre)]
        table(rs, ["frame_idx", "timestamp", "class", "x", "y", "dist_m", "yaw_deg"])
    elif cmd == "export":
        with open(a[1], "w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            n = 0
            for sp in ["train", "val"]:
                for i, f in enumerate(label_files(sp)):
                    for r in rows(sp, i, f):
                        w.writerow(r); n += 1
        print("wrote %d rows to %s" % (n, a[1]))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
