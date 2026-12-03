"""Extract I24-3D.zip with Python's zipfile module.

The standard unzip tool refuses this file because of one broken entry. Python can read it safely.
Safety checks: the unpacked size must be close to the archive size, and no path may leave the target folder.
zipfile also checks the CRC-32 checksum of every file while reading it.

Usage: python scripts/extract_i24_3d.py <path to I24-3D.zip> <output folder>
"""
import os, sys, zipfile, shutil
src, dst = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(src)
infos = [i for i in z.infolist() if not i.filename.endswith("/") and ".~lock" not in i.filename]
total = sum(i.file_size for i in infos)
print("members %d, uncompressed %.2f GB, archive %.2f GB" % (len(infos), total/1e9, os.path.getsize(src)/1e9))
# The data is video, which barely compresses. A much larger unpacked size would be suspicious.
assert total < 1.2 * os.path.getsize(src), "uncompressed size implausible"
skipped = []
for i in infos:
    name = i.filename.rstrip("/")
    # Refuse paths that could write outside the output folder.
    if name.startswith("/") or ".." in name.split("/"):
        raise SystemExit("unsafe path: " + i.filename)
    out = os.path.join(dst, name)
    if os.path.isdir(out):                       # the broken 'README.txt//' entry
        skipped.append(i.filename); continue
    if os.path.exists(out) and os.path.getsize(out) == i.file_size:
        continue                                 # already extracted: skip it, so the script can resume
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # Write to a .part file first, so a stopped run never leaves a half-written file.
    with z.open(i) as r, open(out + ".part", "wb") as w:
        shutil.copyfileobj(r, w, 16 << 20)       # zipfile checks the CRC at the end
    os.replace(out + ".part", out)
    print("ok", name, "%.2f GB" % (i.file_size/1e9), flush=True)
print("DONE; skipped:", skipped)
