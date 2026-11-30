"""Extract I24-3D.zip with Python zipfile (unzip 6.0 rejects it as 'overlapped components').
Guards: sum of uncompressed sizes must be ~ archive size (no bomb), no absolute/.. paths.
zipfile verifies each member's CRC-32 while reading."""
import os, sys, zipfile, shutil
src, dst = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(src)
infos = [i for i in z.infolist() if not i.filename.endswith("/") and ".~lock" not in i.filename]
total = sum(i.file_size for i in infos)
print("members %d, uncompressed %.2f GB, archive %.2f GB" % (len(infos), total/1e9, os.path.getsize(src)/1e9))
assert total < 1.2 * os.path.getsize(src), "uncompressed size implausible"
skipped = []
for i in infos:
    name = i.filename.rstrip("/")
    if name.startswith("/") or ".." in name.split("/"):
        raise SystemExit("unsafe path: " + i.filename)
    out = os.path.join(dst, name)
    if os.path.isdir(out):                       # e.g. malformed 'README.txt//' entry
        skipped.append(i.filename); continue
    if os.path.exists(out) and os.path.getsize(out) == i.file_size:
        continue                                 # already extracted (resume)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with z.open(i) as r, open(out + ".part", "wb") as w:
        shutil.copyfileobj(r, w, 16 << 20)       # CRC checked at EOF by zipfile
    os.replace(out + ".part", out)
    print("ok", name, "%.2f GB" % (i.file_size/1e9), flush=True)
print("DONE; skipped:", skipped)
