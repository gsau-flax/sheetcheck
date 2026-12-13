"""对格 v4（最终版）：四角 → 单应变换 → 6 列 × 10 行等分裁格，纯几何、无猜线。

设计原则：
  1. 四角由人点或自动检测给出，程序不改动它 —— 所以"看到什么就裁什么"，不会偷偷漂移。
  2. 网格 = 单应变换下的等分线，纸面有弧度也只差几个像素，不会错行错列。
  3. 裁片内缩 inset 像素，去掉棱线，数字完整。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import grid10 as G          # noqa: E402

FIELDS = ["zhu_gao", "gong_yi", "fen_jing", "fen_zhi", "dan_zhu", "bu_shi"]
NCOL, NROW = 6, 10
CW, CH = 1200, 2000          # 拉正画布：列 200px、行 200px


def _M(pts, cw=CW, ch=CH):
    src = np.array(pts, np.float32)
    dst = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32)
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src)


def grid_page(pts, ncol=NCOL, nrow=NROW):
    """返回画在原图上的网格线段（页面坐标），给前端预览用"""
    M, Mi = _M(pts)

    def pg(u, v):
        p = Mi @ np.array([u * CW, v * CH, 1.0])
        return [round(float(p[0] / p[2]), 1), round(float(p[1] / p[2]), 1)]

    h, v = [], []
    for j in range(nrow + 1):
        vv = j / nrow
        h.append([pg(0, vv), pg(1, vv)])
    for i in range(ncol + 1):
        uu = i / ncol
        v.append([pg(uu, 0), pg(uu, 1)])
    quad = [pg(0, 0), pg(1, 0), pg(1, 1), pg(0, 1)]
    return {"h": h, "v": v, "quad": quad}


def build(key, band_pts, inset=6):
    """band_pts: {band: 4x2} → {cells:[{crop,row,field,quad,box}]}"""
    im = G.imread_u(G.page_image(key))
    cells = []
    for band, pts in band_pts.items():
        M, Mi = _M(pts)
        w = cv2.warpPerspective(im, M, (CW, CH), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
        for r in range(NROW):
            for c in range(NCOL):
                x0 = c * CW / NCOL + inset
                x1 = (c + 1) * CW / NCOL - inset
                y0 = r * CH / NROW + inset
                y1 = (r + 1) * CH / NROW - inset
                crop = w[int(y0):int(y1), int(x0):int(x1)].copy()
                if crop.size == 0:
                    continue
                q = []
                for (px, py) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
                    p = Mi @ np.array([px, py, 1.0])
                    q.append([float(p[0] / p[2]), float(p[1] / p[2])])
                qa = np.array(q, np.float32)
                box = [float(qa[:, 0].min()), float(qa[:, 1].min()),
                       float(qa[:, 0].max()), float(qa[:, 1].max())]
                cells.append({"pos": band, "row": r + 1, "field": FIELDS[c],
                              "crop": crop, "quad": q, "box": box})
    return {"key": key, "cells": cells, "im": im}


def write_job(key, r, job_path=ROOT / "job.json"):
    job = json.loads(job_path.read_text(encoding="utf-8"))
    items = [i for i in job["items"] if i["page"] != key]
    for c in r["cells"]:
        name = "crops/%s_%s_%d_%s.jpg" % (key, c["pos"], c["row"], c["field"])
        out = ROOT / name.replace("/", "\\")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", c["crop"], [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(str(out))
        items.append({"id": "%s_%s_%d_%s" % (key, c["pos"], c["row"], c["field"]),
                      "page": key, "pos": c["pos"], "row": c["row"], "field": c["field"],
                      "crop": name, "box": c["box"], "quad": c["quad"],
                      "species": job.get("species", "胡麻"), "code": job.get("code", "flax")})
    items.sort(key=lambda i: (i["page"], 0 if i.get("pos") == "upper" else 1, i["row"],
                              FIELDS.index(i["field"]) if i["field"] in FIELDS else 0))
    job["items"] = items
    job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    (ROOT / "job.js").write_text("window.KZ_JOB=" + json.dumps(job, ensure_ascii=False) + ";",
                                 encoding="utf-8")
    return len(items)


def sheet(r, path):
    """把某一页（两表）裁片拼成对照图，肉眼验收用"""
    rows = []
    for band in ("upper", "lower"):
        for row in range(1, NROW + 1):
            line = []
            lab = np.full((76, 26, 3), 255, np.uint8)
            cv2.putText(lab, str(row), (3, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            line.append(cv2.copyMakeBorder(lab, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(0, 200, 0)))
            for f in FIELDS:
                c = next((c for c in r["cells"] if c["pos"] == band and c["row"] == row
                          and c["field"] == f), None)
                img = (np.full((76, 132, 3), 205, np.uint8) if c is None
                       else cv2.resize(c["crop"], (132, 76)))
                line.append(cv2.copyMakeBorder(img, 1, 1, 1, 1, cv2.BORDER_CONSTANT,
                                               value=(0, 200, 0)))
            rows.append(np.hstack(line))
    cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(path))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--upper", default="")
    ap.add_argument("--lower", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    bp = {}
    for band, s in (("upper", a.upper), ("lower", a.lower)):
        if s:
            bp[band] = [[float(v) for v in p.split(",")] for p in s.split()]
    if not bp:
        d = json.loads((ROOT / "anchors.json").read_text(encoding="utf-8"))
        bp = {k: v for k, v in d.get(a.key, {}).items()}
    r = build(a.key, bp)
    print("cells", len(r["cells"]))
    if a.sheet:
        sheet(r, ROOT / a.sheet)
        print("sheet", a.sheet)
    if a.write:
        print("job items", write_job(a.key, r))
