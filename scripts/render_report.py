#!/usr/bin/env python3
"""Turn report/report.md into one HTML file, report/report.html, with the images built in.

Usage: python scripts/render_report.py
"""
import base64, os, re
import markdown

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = os.path.join(PROJ, "report")
html = markdown.markdown(open(os.path.join(d, "report.md")).read(), extensions=["tables", "fenced_code"])


def embed(m):
    """Replace an image path with the image itself (base64), so the HTML file needs no other files."""
    src = m.group(1)
    p = os.path.join(d, src)
    if not os.path.exists(p):
        return m.group(0)
    mime = "image/png" if p.endswith(".png") else "image/jpeg"
    return 'src="data:%s;base64,%s"' % (mime, base64.b64encode(open(p, "rb").read()).decode())


html = re.sub(r'src="([^"]+)"', embed, html)
# Simple page style, also suitable for printing.
css = """body{font-family:Georgia,'Times New Roman',serif;max-width:980px;margin:2em auto;padding:0 1em;color:#0b0b0b;
line-height:1.5;background:#fcfcfb}h1{font-size:1.7em}h2{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:1.6em}
img{max-width:100%;display:block;margin:1em auto 0}em{color:#52514e}table{border-collapse:collapse;margin:1em 0;font-size:.9em}
th,td{border:1px solid #ccc;padding:.3em .6em;text-align:left}th{background:#f0efec}code,pre{background:#f0efec;font-size:.85em}
pre{padding:.8em;overflow-x:auto}@media print{body{max-width:none}h2{page-break-after:avoid}img,table{page-break-inside:avoid}}"""
out = os.path.join(d, "report.html")
open(out, "w").write("<!DOCTYPE html><html><head><meta charset='utf-8'><title>CAP 5415 project report</title>"
                     "<style>%s</style></head><body>%s</body></html>" % (css, html))
print("->", out, "%.1f MB" % (os.path.getsize(out) / 1e6))
