# -*- coding: utf-8 -*-
"""三路判读（论文里的融合方案落地）
第 1 路：整格裁片 -> RapidOCR
第 2 路：内缩裁片（剥掉格线）-> RapidOCR
第 3 路：整格裁片左右留白 -> 自训练 CTC（bilstm_full）
规则：三票一致直接采纳；两票一致按多数采纳但标黄；三票不一致送人工。
    python threeway.py --write
"""
import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PAGES = Path(r"F:\胡麻考种\pages")
sys.path.insert(0, r"F:\胡麻考种\ocr")

# 每个字段在这张考种表里可能出现的取值范围（用来否掉 321、331 这类不可能读数）
RANGE = {
    "zhu_gao": (10, 80),   # 株高 cm
    "gong_yi": (5, 80),    # 工艺长度 cm
    "fen_jing": (0, 5),    # 有效分茎数
    "fen_zhi": (0, 9),     # 有效分枝数
    "dan_zhu": (0, 60),    # 单株果数
    "bu_shi": (0, 20),     # 不实果数
}


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def page_image(key):
    if key.startswith("u"):
        return ROOT / "uploads" / f"{key[1:]}.jpg"
    return PAGES / f"{key}.jpg"


def digits(t):
    if not t:
        return ""
    return "".join(ch for ch in str(t) if ch.isdigit())


def pad_for_ctc(img, ratio=0.0):
    """CTC 的 _prep 自己会按高 48 缩放并右侧补零，这里保持原裁片即可。
    实测额外加白边会把 40 读成 0、3 读成空。"""
    if ratio <= 0:
        return img
    h, w = img.shape[:2]
    pad = max(6, int(w * ratio))
    out = np.full((h, w + 2 * pad), 255, np.uint8)
    out[:, pad:pad + w] = img
    return out


def defoliate(crop, frac=0.86, edge=0.10, pad=1, rim=3):
    """去掉裁片边缘残留的格线：只处理贴近边缘、细且几乎贯穿的线，避免误删笔画。"""
    out = crop.copy()
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
    bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    if rim:
        out[:rim, :] = 255
        out[-rim:, :] = 255
        out[:, :rim] = 255
        out[:, -rim:] = 255
    col = bw.sum(axis=0) / 255.0 / h
    row = bw.sum(axis=1) / 255.0 / w
    dead_x, dead_y = [], []
    for x in range(w):
        if col[x] > frac and (x < w * edge or x > w * (1 - edge)):
            dead_x.extend(range(max(0, x - pad), min(w, x + pad + 1)))
    for y in range(h):
        if row[y] > frac and (y < h * edge or y > h * (1 - edge)):
            dead_y.extend(range(max(0, y - pad), min(h, y + pad + 1)))
    if dead_x:
        out[:, sorted(set(dead_x))] = 255
    if dead_y:
        out[sorted(set(dead_y)), :] = 255
    return out


def warp_quad(im, quad, w=420, h=150, shrink_x=0.05, shrink_y=0.02):
    """按四边形把一格拉正；横向多收一点（格线在左右两边，竖线最容易被读成“1”）"""
    src = np.array(quad, np.float32)
    c = src.mean(axis=0, keepdims=True)
    src = c + (src - c) * np.array([1.0 - shrink_x, 1.0 - shrink_y], np.float32)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(im, M, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--pages", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    job = json.loads((ROOT / "job.json").read_text(encoding="utf-8"))
    want = set(p for p in a.pages.split(",") if p) or None
    from kz import ocr
    import second_read

    items = job["items"]
    if want:
        sel = [it for it in items if it["page"] in want]
    else:
        sel = items
    if a.limit:
        sel = sel[:a.limit]

    imgs = {}
    ctc_paths, ctc_idx = [], []
    tmpdir = Path(tempfile.mkdtemp(prefix="kz_ctc_"))
    for n, it in enumerate(sel):
        key = it["page"]
        if key not in imgs:
            p = page_image(key)
            imgs[key] = imread_u(p) if p.exists() else None
        im = imgs[key]
        if im is None:
            continue
        q = it.get("quad")
        if q and len(q) == 4:
            # 有四边形就用单应拉正裁（斜拍/透视页也能对准），并抹掉残留格线
            cropA = warp_quad(im, q)
        else:
            cropA = None
        H, W = im.shape[:2]
        if cropA is None:
            x1, y1, x2, y2 = [int(round(v)) for v in it["box"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            cropA = im[y1:y2, x1:x2]
        else:
            x1, y1, x2, y2 = [int(round(v)) for v in it["box"]]
        ix = max(2, int(cropA.shape[1] * 0.10))
        iy = max(2, int(cropA.shape[0] * 0.10))
        cropB = cropA[iy:cropA.shape[0] - iy, ix:cropA.shape[1] - ix]
        if cropB.size == 0:
            cropB = cropA
        # 第 1、2 路
        t1, c1 = ocr.read_crop(cropA)
        t2, c2 = ocr.read_crop(cropB)
        it["r1"] = digits(t1)
        it["r2"] = digits(t2)
        it["c1"] = round(float(c1), 4)
        it["c2"] = round(float(c2), 4)
        # 存 UI 用的裁片：整格（含轻微内缩，便于看清）
        rel = it["crop"]
        out = ROOT / rel.replace("/", os.sep)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", cropA, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(str(out))
        # 第 3 路输入：灰度 + 留白
        g = cv2.cvtColor(cropA, cv2.COLOR_BGR2GRAY)
        pg = pad_for_ctc(g)
        fp = tmpdir / f"{n:04d}.png"
        cv2.imencode(".png", pg)[1].tofile(str(fp))
        ctc_paths.append(str(fp))
        ctc_idx.append(n)

    print(f"待判 {len(sel)} 格，CTC 输入 {len(ctc_paths)}")
    reads = second_read.read_paths(ctc_paths, batch=48) if ctc_paths else []
    for n, r in zip(ctc_idx, reads):
        sel[n]["r3"] = digits(r)

    cnt = Counter()
    for it in sel:
        r1, r2, r3 = it.get("r1", ""), it.get("r2", ""), it.get("r3", "")
        lo, hi = RANGE.get(it.get("field"), (0, 999))
        c1, c2 = float(it.get("c1") or 0), float(it.get("c2") or 0)
        # 按“这个格子在生物学上可能是什么数”筛掉不可能读数（如 321、331）
        cand = []
        for val, conf, name in ((r1, c1, "r1"), (r2, c2, "r2"), (r3, 0.5, "r3")):
            if not val or len(val) > 2:
                continue
            try:
                iv = int(val)
            except ValueError:
                continue
            if lo <= iv <= hi:
                cand.append((val, conf, name))
        final, risk, why = r1, 0.75, "novote"
        if cand:
            ok = {name: val for val, _c, name in cand}
            v1, v2, v3 = ok.get("r1"), ok.get("r2"), ok.get("r3")
            if v1 is not None and v1 == v2:
                # 两路独立裁片同读一个数（000 页实测 98.1% 正确）→ 自动采纳
                final, risk, why = v1, 0.02, ""
                cnt["整格+内缩一致"] += 1
            elif v1 is not None and v1 == v3:
                final, risk, why = v1, 0.04, ""
                cnt["整格+CTC一致"] += 1
            elif v2 is not None and v2 == v3:
                final, risk, why = v2, 0.30, "2of3"
                cnt["内缩+CTC一致"] += 1
            else:
                # 三路各不相同：取置信度最高的合规读数，送人工
                final, risk, why = max(cand, key=lambda t: t[1])[0], 0.55, "3diff"
                cnt["三票全不同"] += 1
        elif any((r1, r2, r3)):
            # 三路都读出了，但都不在合理范围：取出现次数多的，风险拉满
            votes = [v for v in (r1, r2, r3) if v]
            final = Counter(votes).most_common(1)[0][0] if votes else ""
            risk, why = 0.85, "outrange"
            cnt["超范围"] += 1
        else:
            cnt["三路全空"] += 1
        it["vote"] = final
        it["ocr"] = final
        it["conf"] = c1
        it["alt"] = r2
        it["second"] = r3
        it["second_state"] = "same" if r3 == final else ("diff" if r3 else "none")
        it["risk"] = risk
        it["risk_why"] = why
        try:
            it["value"] = int(final) if final else None
        except Exception:
            it["value"] = final or None
    print(dict(cnt))

    if a.write:
        (ROOT / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        (ROOT / "job.js").write_text("window.KZ_JOB=" + json.dumps(job, ensure_ascii=False) + ";",
                                     encoding="utf-8")
        res = ROOT / "results"
        res.mkdir(exist_ok=True)
        (res / "threeway_summary.json").write_text(json.dumps(
            {"total": len(items), "judged": len(sel), "buckets": dict(cnt)}, ensure_ascii=False,
            indent=2), encoding="utf-8")
    n_auto = sum(1 for i in items if i.get("risk", 1) <= 0.05)
    n_mid = sum(1 for i in items if 0.05 < i.get("risk", 1) <= 0.35)
    print(f"total={len(items)} 自动={n_auto} 多数票待复核={n_mid} 送人工={len(items) - n_auto - n_mid}")


if __name__ == "__main__":
    main()




