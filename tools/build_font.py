"""Subset the headline font (Iansui / 芫荽, OFL 1.1, Taiwan standard glyphs) to the characters used in headings and large labels.
usage: python tools/build_font.py /path/to/package   (npm pack @fontsource/iansui, then unpack)"""
import io, re, sys, glob, os
from fontTools import merge, subset
from fontTools.ttLib import TTFont
pkg = sys.argv[1]; html = open("index.html", encoding="utf-8").read()
text = "".join(re.findall(r"<h[123][^>]*>(.*?)</h[123]>", html, re.S)) + "0123456789. 秒"
need = {ord(c) for c in re.sub(r"<[^>]+>", "", text) if c.strip()} | {32}
parts = []
for f in sorted(glob.glob(os.path.join(pkg, "files", "*-400-normal*.woff2"))):
    font = TTFont(f); hit = need & set(font.getBestCmap())
    if not hit: continue
    need -= hit; o = subset.Options(); o.layout_features = []; s = subset.Subsetter(o); s.populate(unicodes=hit); s.subset(font)
    font.flavor = None; b = io.BytesIO(); font.save(b); p = f"/tmp/_part{len(parts)}.ttf"; open(p, "wb").write(b.getvalue()); parts.append(p)
m = merge.Merger().merge(parts); m.flavor = "woff2"; m.save("fonts/heading-kai.woff2")
print(len(parts), "parts,", os.path.getsize("fonts/heading-kai.woff2") // 1024, "KB, missing:", "".join(map(chr, need)))
