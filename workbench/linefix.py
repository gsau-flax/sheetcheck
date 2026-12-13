"""用"灰度梯度整行/整列"找真实格线，再把格线拟合成等距点阵，回写四角。

为什么用梯度：这批手拍照片纸面很暗（中位数 160），直接阈值化整张表都是"黑"；
但格线是细而陡的边缘，对 y 求一阶差分之后，格线所在那一行几乎每个 x 都有响应，
而数字只有一小段有响应——用"有多少比例的 x 有强梯度"就能把线挑出来。
000 页实测：行线找回 295/341/386/431/474/520/565/610/655/702/747（真值 299…749），
列线 144/241/341/440/541/643/742（真值 147…742），误差 ≤4px。

拟合：检测到的线可能缺几条，按 round((y-y0)/d) 指派序号后最小二乘重估 y0、d，
再外推成 11 条（行）/ 7 条（列），所以缺一条不致命。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import anchor4 as A4   # noqa: E402
import grid10 as G     # noqa: E402

ANCH = ROOT / "anchors.json"
BIAS = 4.0     # 梯度峰落在线的上/左边缘，回补半个线宽


def load_gray(key):
    return cv2.imdecode(np.fromfile(str(G.page_image(key)), np.uint8), cv2.IMREAD_GRAYSCALE)


def peaks(g, x0, x1, y0, y1, axis="row", thr=0.45, minsep=10):
    gg = cv2.GaussianBlur(g, (3, 3), 0).astype(np.int16)
    if axis == "row":
        d = np.abs(np.diff(gg, axis=0))[y0:y1, x0:x1]
        f = (d > 18).mean(axis=1)
        base = y0
    else:
        d = np.abs(np.diff(gg, axis=1))[y0:y1, x0:x1]
        f = (d > 18).mean(axis=0)
        base = x0
    out = []
    for i in range(2, len(f) - 2):
        if f[i] >= f[i - 2:i + 3].max() and f[i] > thr:
            if out and i - out[-1][0] < minsep:
                if f[i] > out[-1][1]:
                    out[-1] = (i, float(f[i]))
                continue
            out.append((i, float(f[i])))
    return [p + base for p, _ in out]


def fit_lattice(vals, n, span_guess, prior=None, prior_w=0.08):
    """把检测到的线拟合成 n 条等距线，返回 (起点, 间距, 残差)。

    - 检测线多于 n 条（比如多出"平均"行那条）：枚举连续 n 条窗口，
      取"拟合残差 + 与先验中心的距离×prior_w"最小的窗口；
      先验就是当前四角，人工/App 标的四角大致是对的，用它排除多出来的线。
    - 少于 n 条：按 round((y-y0)/d) 指派序号后最小二乘重估，再外推。
    """
    vals = sorted(float(v) for v in vals)
    if len(vals) < 3:
        return None
    ks = np.arange(n, dtype=float)
    best = None
    if len(vals) >= n:
        for st in range(0, len(vals) - n + 1):
            w = np.array(vals[st:st + n])
            A = np.vstack([np.ones(n), ks]).T
            sol, *_ = np.linalg.lstsq(A, w, rcond=None)
            res = float(np.abs(A @ sol - w).mean())
            pen = 0.0
            if prior is not None:
                pen = prior_w * abs(float((sol[0] + sol[1] * (n - 1) / 2.0)) - prior)
            if best is None or res + pen < best[2] + best[4]:
                best = (float(sol[0]), float(sol[1]), res, list(range(n)), pen)
        return best[:4] if best else None
    # 线不足：指派序号 + 外推
    diffs = np.diff(vals)
    pick = [d for d in diffs if d > span_guess * 0.4]
    d0 = float(np.median(pick)) if pick else float(np.median(diffs))
    for v in vals:
        for k in range(n):
            y0 = v - k * d0
            idx = [int(round((x - y0) / d0)) for x in vals]
            if len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) > n - 1:
                continue
            A = np.vstack([np.ones(len(vals)), np.array(idx, float)]).T
            sol, *_ = np.linalg.lstsq(A, np.array(vals, float), rcond=None)
            res = float(np.abs(A @ sol - np.array(vals, float)).mean())
            if best is None or res < best[2]:
                best = (float(sol[0]), float(sol[1]), res, sorted(set(idx)))
    return best


def skew_deg(g, x0, x1, y0, y1, lim=9.0):
    """估计表体的倾斜角（度）。只取近水平的边段，返回中位数。"""
    sub = g[y0:y1, x0:x1]
    e = cv2.Canny(sub, 40, 130)
    ls = cv2.HoughLinesP(e, 1, np.pi / 720, 60,
                         minLineLength=int((x1 - x0) * 0.45), maxLineGap=10)
    angs = []
    if ls is not None:
        for l in ls:
            xa, ya, xb, yb = l[0]
            a = np.degrees(np.arctan2(yb - ya, xb - xa))
            if abs(a) <= lim:
                angs.append(a)
    if len(angs) < 3:
        return 0.0
    return float(np.median(angs))


def rotate(g, deg):
    h, w = g.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE), M


def unrotate(pts, M):
    Mi = cv2.invertAffineTransform(M)
    out = []
    for x, y in pts:
        p = Mi @ np.array([x, y, 1.0])
        out.append((float(p[0]), float(p[1])))
    return out


def fit_prior(vals, n, p0, pd, tol=0.30, minn=4):
    """按"当前四角"给的等距点阵给检测线编号，再最小二乘重估间距与起点。

    关键是编号必须来自先验，不能从检测到的第一条线当 0 号：
    u3990 上表只检测到下半部分 5 条行线，若把第一条当 0 号，整张表会被
    外推到页面外面；用先验编号就能认出它们是 6~10 号，从而正确外推回 0 号。
    """
    idx = {}
    for v in sorted(float(x) for x in vals):
        k = int(round((v - p0) / pd))
        if 0 <= k <= n - 1 and abs(v - (p0 + k * pd)) < tol * pd:
            idx.setdefault(k, []).append(v)
    if len(idx) < minn:
        return None
    ks = np.array(sorted(idx), float)
    vs = np.array([float(np.mean(idx[int(k)])) for k in ks])
    A = np.vstack([np.ones(len(ks)), ks]).T
    sol, *_ = np.linalg.lstsq(A, vs, rcond=None)
    a, b = float(sol[0]), float(sol[1])
    if not (0.85 <= b / pd <= 1.18):
        return None
    res = float(np.abs(A @ sol - vs).mean())
    return a, b, res, [int(k) for k in ks]


def solve(key, band, verbose=True):
    g = load_gray(key)
    q = np.array(json.loads(ANCH.read_text(encoding="utf-8"))[key][band], np.float32)
    x0, x1 = int(q[:, 0].min()), int(q[:, 0].max())
    y0, y1 = int(q[:, 1].min()), int(q[:, 1].max())
    h, w = g.shape
    th = skew_deg(g, x0, x1, y0, y1)
    gr, M = rotate(g, th)
    if verbose:
        print(f"{key} {band} 倾斜 {th:+.2f}°")
    ry0, ry1 = max(0, y0 - 40), min(h, y1 + 40)
    rows = peaks(gr, x0 + 12, x1 - 12, ry0, ry1, "row")
    cx0, cx1 = max(0, x0 - 40), min(w, x1 + 40)
    cols = peaks(gr, cx0, cx1, y0 + 8, y1 - 8, "col")
    pyd = (y1 - y0) / A4.NROW
    pxd = (x1 - x0) / A4.NCOL
    fr = fit_prior(rows, A4.NROW + 1, float(y0), pyd)
    fc = fit_prior(cols, A4.NCOL + 1, float(x0), pxd)
    if verbose:
        print(f"          行线检测 {rows}")
        print(f"          列线检测 {cols}")
        print(f"          行拟合 {fr}  列拟合 {fc}")
    if fr is None or fc is None:
        print(f"{key} {band} 线不足，跳过")
        return None
    ry, rd = fr[0] + BIAS, fr[1]
    rx, cd = fc[0] + BIAS, fc[1]
    if not (0.7 <= rd / pyd <= 1.4):
        print(f"{key} {band} 行距异常 {rd:.1f}，跳过")
        return None
    if not (0.7 <= cd / pxd <= 1.4):
        print(f"{key} {band} 列距异常 {cd:.1f}，跳过")
        return None
    quad = [[rx, ry], [rx + A4.NCOL * cd, ry],
            [rx + A4.NCOL * cd, ry + A4.NROW * rd], [rx, ry + A4.NROW * rd]]
    quad = [list(p) for p in unrotate(quad, M)]
    if verbose:
        print(f"          新四角 {[[round(p[0],1),round(p[1],1)] for p in quad]}")
    return quad


def main():
    key = sys.argv[1]
    bands = sys.argv[2].split(",") if len(sys.argv) > 2 else ["upper", "lower"]
    ap = "--apply" in sys.argv
    d = json.loads(ANCH.read_text(encoding="utf-8"))
    for b in bands:
        q = solve(key, b)
        if q and ap:
            d[key][b] = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in q]
    if ap:
        ANCH.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("已写回 anchors.json")


if __name__ == "__main__":
    main()
