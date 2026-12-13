#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a synthetic field book so the workbench can be tried without data.

Creates, inside workbench/:
    job.js, job.json      the job the UI and server read
    crops/<id>.png        one crop per cell, cut from the page image
    thumbs/<page>.jpg     the whole page, used for the position locator

The synthetic numbers are printed on the page, then "read" by a simulated
recogniser with a realistic error rate, so the low-confidence and missing
queues actually contain something on the first run.

    python tools/make_demo_job.py
"""
from __future__ import annotations

import json
import random
import pathlib

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
WB = ROOT / "workbench"
CROPS = WB / "crops"
THUMBS = WB / "thumbs"

# (field key, label, low, high)
FIELDS = [
    ("zhu_gao", "Plant height", 45, 120),
    ("gong_yi", "Technical length", 25, 60),
    ("fen_jing", "Basal branches", 0, 4),
    ("fen_zhi", "Branches", 2, 9),
    ("guo_shu", "Capsules per plant", 8, 60),
    ("bu_shi", "Sterile capsules", 0, 6),
]
PAGES = ["demo-001", "demo-002"]
ROWS_PER_HALF = 6
PAGE_W, PAGE_H = 1200, 1600
X0, COL_W = 60, 180
FONT_PATHS = [r"C:\Windows\Fonts\arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def font(size):
    for p in FONT_PATHS:
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def half_origin(pos):
    return 140 if pos == "upper" else 880


def cell_box(pos, row, col):
    y = half_origin(pos) + (row - 1) * 100
    x = X0 + (col - 1) * COL_W
    return [x, y, x + COL_W, y + 100]


def garble(text, rng):
    """Swap, drop or duplicate one digit: a plausible recogniser error."""
    if not text:
        return text
    i = rng.randrange(len(text))
    mode = rng.choice(["swap", "drop", "dup"])
    if mode == "swap":
        return text[:i] + str((int(text[i]) + rng.choice([-2, -1, 1, 2])) % 10) + text[i + 1:]
    if mode == "drop":
        return text[:i] + text[i + 1:] or "0"
    return text[:i] + text[i] + text[i:]


def main():
    rng = random.Random(20260601)
    CROPS.mkdir(parents=True, exist_ok=True)
    THUMBS.mkdir(parents=True, exist_ok=True)
    f34, f26, f18 = font(34), font(26), font(18)

    items, pages = [], {}
    for page in PAGES:
        img = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        d = ImageDraw.Draw(img)
        d.text((X0, 40), f"DEMO FIELD BOOK  {page}", fill="black", font=f26)
        for pos in ("upper", "lower"):
            top = half_origin(pos) - 30
            d.text((X0, top - 26), pos.upper(), fill="#444", font=f18)
            for r in range(ROWS_PER_HALF + 1):
                y = half_origin(pos) + r * 100
                d.line([(X0, y), (X0 + COL_W * len(FIELDS), y)], fill="black")
            for c in range(len(FIELDS) + 1):
                x = X0 + c * COL_W
                d.line([(x, half_origin(pos)), (x, half_origin(pos) + ROWS_PER_HALF * 100)], fill="black")
            for c, (_, label, _, _) in enumerate(FIELDS, start=1):
                d.text((X0 + (c - 1) * COL_W + 8, half_origin(pos) - 28), label[:14], fill="#333", font=f18)

        # pass 1: pick the true values, so a plant's context is consistent
        truth = {}
        for pos in ("upper", "lower"):
            for row in range(1, ROWS_PER_HALF + 1):
                for c, (key, _, lo, hi) in enumerate(FIELDS, start=1):
                    truth[(pos, row, key)] = rng.randint(lo, hi)

        # pass 2: print, cut, and simulate the read
        for pos in ("upper", "lower"):
            for row in range(1, ROWS_PER_HALF + 1):
                plant = (pos, row)
                context = {label: str(truth[(pos, row, key)]) for key, label, _, _ in FIELDS}
                for c, (key, label, _, _) in enumerate(FIELDS, start=1):
                    val = truth[(pos, row, key)]
                    box = cell_box(pos, row, c)
                    d.text((box[0] + 55, box[1] + 26), str(val), fill="black", font=f34)
                    cid = f"{page}_{pos}_{row}_{key}"
                    img.crop(tuple(box)).save(CROPS / f"{cid}.png")

                    r = rng.random()
                    if r < 0.04:
                        ocr, value, conf = "", None, 0.0
                    elif r < 0.16:
                        ocr = garble(str(val), rng)
                        value = int(ocr) if ocr.isdigit() else None
                        conf = round(rng.uniform(0.35, 0.85), 2)
                    else:
                        ocr, value, conf = str(val), val, round(rng.uniform(0.86, 1.0), 2)

                    items.append({
                        "id": cid, "code": "demo", "species": "demo",
                        "page": page, "pos": pos, "row": row,
                        "field": key, "label": label,
                        "value": value, "ocr": ocr, "conf": conf,
                        "crop": f"crops/{cid}.png",
                        "box": box,
                        "context": {k: v for k, v in context.items() if k != label},
                    })

        img.resize((PAGE_W // 2, PAGE_H // 2)).save(THUMBS / f"{page}.jpg", quality=82)
        pages[page] = {"w": PAGE_W, "h": PAGE_H}

    job = {
        "code": "demo", "crop": "demo",
        "species": [{"code": "demo", "crop": "Demo", "n": len(items)}],
        "pages": pages, "items": items,
    }
    (WB / "job.js").write_text("window.KZ_JOB = " + json.dumps(job, ensure_ascii=False) + ";\n", encoding="utf-8")
    (WB / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    print(f"demo job: {len(items)} cells on {len(pages)} pages -> {WB}")


if __name__ == "__main__":
    main()
