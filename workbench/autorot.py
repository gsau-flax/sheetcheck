"""在 (theta, s, dx, dy) 上搜索，让格内读数尽可能落在合理区间。

用于强透视/纸面倾斜的页面（四角只定了大致位置时，纯平移救不回来，
需要连带旋转与尺度一起搜）。score 直接用 autody.sample_score（真实裁片 + OCR）。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import grid10 as G          # noqa: E402
import autody as AD         # noqa: E402

ANCH = ROOT / "anchors.json"


def xform(pts, theta, s):
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    t = math.radians(theta)
    c, si = math.cos(t), math.sin(t)
    out = []
    for x, y in pts:
        x, y = (x - cx) * s, (y - cy) * s
        out.append([cx + x * c - y * si, cy + x * si + y * c])
    return out


def search(key, band, thetas=range(-8, 9, 2), scales=(0.94, 1.0, 1.06),
           offs=(-12, 0, 12), refine=True, apply=False):
    im = G.imread_u(G.page_image(key))
    pts = ANCH and json.loads(ANCH.read_text(encoding="utf-8"))[key][band]
    base, n = AD.sample_score(im, pts, 0, 0)
    print(f"{key} {band} 基准 {base}/{n}", flush=True)
    best = (base, 0, 1.0, 0, 0)
    for th in thetas:
        for s in scales:
            q = xform(pts, th, s)
            for dx in offs:
                for dy in offs:
                    hit, _ = AD.sample_score(im, q, dx, dy)
                    if hit > best[0]:
                        best = (hit, th, s, dx, dy)
                        print(f"   {hit}/{n}  θ={th} s={s} dx={dx:+d} dy={dy:+d}", flush=True)
    if refine:
        h, th, s, dx, dy = best
        for dth in (-1, 0, 1):
            for ds in (-0.03, 0, 0.03):
                for ddx in (-4, 0, 4):
                    for ddy in (-4, 0, 4):
                        q = xform(pts, th + dth, s + ds)
                        hit, _ = AD.sample_score(im, q, dx + ddx, dy + ddy)
                        if hit > best[0]:
                            best = (hit, th + dth, s + ds, dx + ddx, dy + ddy)
                            print(f"   精修 {hit}/{n}  θ={best[1]} s={best[2]:.2f} "
                                  f"dx={best[3]:+d} dy={best[4]:+d}", flush=True)
    h, th, s, dx, dy = best
    print(f"{key} {band} 最终 {h}/{n}  θ={th} s={s:.2f} dx={dx:+d} dy={dy:+d}")
    if apply:
        q = xform(pts, th, s)
        q = [[p[0] + dx, p[1] + dy] for p in q]
        d = json.loads(ANCH.read_text(encoding="utf-8"))
        d[key][band] = [[round(p[0], 1), round(p[1], 1)] for p in q]
        ANCH.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("   已写回 anchors.json")
    return best


if __name__ == "__main__":
    key = sys.argv[1]
    bands = sys.argv[2].split(",") if len(sys.argv) > 2 else ["upper", "lower"]
    ap = "--apply" in sys.argv
    for b in bands:
        search(key, b, apply=ap)
