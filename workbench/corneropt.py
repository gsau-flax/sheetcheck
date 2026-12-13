"""四角坐标下降：直接对 8 个坐标做局部搜索，让格内读数尽量落在合理区间。

比 autody 的 (dx,dy) 强在于允许四角各自移动（相当于微调透视/尺度/旋转），
比 autorot 强在于不是刚性变换。每步限制在 ±20px 内，并保持四边形凸、面积变化 <30%，
避免退化成"把四角拉到字上"的畸形框。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import grid10 as G      # noqa: E402
import autody as AD    # noqa: E402
import anchor4 as A4   # noqa: E402

ANCH = ROOT / "anchors.json"


def area(q):
    q = np.array(q, np.float64)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def convex(q):
    q = np.array(q, np.float64)
    s = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        s.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(v > 0 for v in s) or all(v < 0 for v in s)


def score(im, q):
    return AD.sample_score(im, q, 0, 0)[0]


def descend(key, band, steps=(8, 4), limit=20, apply=False):
    im = G.imread_u(G.page_image(key))
    q0 = json.loads(ANCH.read_text(encoding="utf-8"))[key][band]
    q = [list(map(float, p)) for p in q0]
    best = score(im, q)
    a0 = area(q)
    print(f"{key} {band} 起点 {best}/20", flush=True)
    for st in steps:
        improved = True
        while improved:
            improved = False
            for ci in range(4):
                for ax in (0, 1):
                    for sg in (st, -st):
                        qq = [list(p) for p in q]
                        qq[ci][ax] += sg
                        if abs(qq[ci][ax] - q0[ci][ax]) > limit:
                            continue
                        if not convex(qq):
                            continue
                        if not (0.7 * a0 <= area(qq) <= 1.3 * a0):
                            continue
                        s = score(im, qq)
                        if s > best:
                            best, q, improved = s, qq, True
                            print(f"   {s}/20  角{ci} {'xy'[ax]}{sg:+d}", flush=True)
    print(f"{key} {band} 收敛 {best}/20  {[[round(p[0],1),round(p[1],1)] for p in q]}")
    if apply:
        d = json.loads(ANCH.read_text(encoding="utf-8"))
        d[key][band] = [[round(p[0], 1), round(p[1], 1)] for p in q]
        ANCH.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("   已写回")
    return best


if __name__ == "__main__":
    key = sys.argv[1]
    bands = sys.argv[2].split(",") if len(sys.argv) > 2 else ["upper", "lower"]
    ap = "--apply" in sys.argv
    for b in bands:
        descend(key, b, apply=ap)
