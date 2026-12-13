"""autody.py —— 用"读数是否落在合理范围"自动微调上下位置（也能微调左右）。

对一个表：在 (dx,dy) 上小范围搜索，裁 20 个样本格（株高列 + 工艺列各 10 行），
用 OCR 读数是否「非空且在字段合理区间」计分，分最高者即格子最正的位置。
"""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import grid10 as G           # noqa: E402
import anchor4 as A4         # noqa: E402
from kz import ocr as O      # noqa: E402

RANGE = {"zhu_gao": (10, 80), "gong_yi": (5, 80), "fen_jing": (0, 5),
         "fen_zhi": (0, 9), "dan_zhu": (0, 60), "bu_shi": (0, 20)}
ANCH = ROOT / "anchors.json"


def sample_score(im, pts, dx, dy):
    q = [[p[0] + dx, p[1] + dy] for p in pts]
    M, _ = A4._M(q)
    w = cv2.warpPerspective(im, M, (A4.CW, A4.CH), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    hit, n = 0, 0
    for ci, f in enumerate(A4.FIELDS):
        if f not in ("zhu_gao", "gong_yi"):
            continue
        lo, hi = RANGE[f]
        for r in range(A4.NROW):
            x0 = ci * A4.CW / A4.NCOL + 6
            x1 = (ci + 1) * A4.CW / A4.NCOL - 6
            y0 = r * A4.CH / A4.NROW + 6
            y1 = (r + 1) * A4.CH / A4.NROW - 6
            crop = w[int(y0):int(y1), int(x0):int(x1)]
            n += 1
            t, _ = O.read_crop(crop)
            t = (t or "").strip()
            if t.isdigit() and lo <= int(t) <= hi:
                hit += 1
    return hit, n


def scale_pts(pts, s):
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    return [[cx + (p[0] - cx) * s, cy + (p[1] - cy) * s] for p in pts]


def run_scale(key, band, apply=False):
    import numpy as np
    im = G.imread_u(G.page_image(key))
    base = json.loads(ANCH.read_text(encoding="utf-8"))[key][band]
    b0, n = sample_score(im, base, 0, 0)
    best = (b0, 1.0, 0.0, 0.0)
    for s in np.arange(0.90, 1.101, 0.02):
        sp = scale_pts(base, s)
        for dy in range(-24, 25, 6):
            for dx in (-8, 0, 8):
                sc, _ = sample_score(im, sp, dx, dy)
                if sc > best[0]:
                    best = (sc, s, dx, dy)
    print("%s %-5s 基准 %d/%d → s=%.2f dx=%+d dy=%+d 得 %d/%d"
          % (key, band, b0, n, best[1], best[2], best[3], best[0], n))
    if apply and best[0] > b0:
        d = json.loads(ANCH.read_text(encoding="utf-8"))
        d[key][band] = [[p[0] + best[2], p[1] + best[3]]
                        for p in scale_pts(base, best[1])]
        ANCH.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("   已写回")
    return best


def run(key, band, rng=20, step=4, apply=False):
    im = G.imread_u(G.page_image(key))
    base = json.loads(ANCH.read_text(encoding="utf-8"))[key][band]
    b0, n = sample_score(im, base, 0, 0)
    best = (b0, 0, 0)
    for dy in range(-rng, rng + 1, step):
        for dx in (-8, -4, 0, 4, 8):
            s, _ = sample_score(im, base, dx, dy)
            if s > best[0]:
                best = (s, dx, dy)
    print("%s %-5s 基准 %d/%d → dx=%+d dy=%+d 得 %d/%d"
          % (key, band, b0, n, best[1], best[2], best[0], n))
    if apply and best[0] > b0:
        d = json.loads(ANCH.read_text(encoding="utf-8"))
        d[key][band] = [[p[0] + best[1], p[1] + best[2]] for p in base]
        ANCH.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("   已写回")
    return best


if __name__ == "__main__":
    k = sys.argv[1]
    bands = sys.argv[2].split(",") if len(sys.argv) > 2 else ["upper", "lower"]
    do = "--apply" in sys.argv
    for b in bands:
        run(k, b, apply=do)
