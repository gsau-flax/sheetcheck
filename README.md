# SheetCheck · 考种核查工作台

Turn a photographed field book into a reviewable table: **one cell per screen**, a keyboard/thumb-speed decision for every cell, and a progress log you can export.

This repository contains the **review layer** of the pipeline described in *"Review allocation, not recognition accuracy: turning photographed flax field books into auditable trial tables"* (in preparation). It does **not** contain field-book photographs, label tables, model weights or the manuscript, which remain with the authors.

[中文说明在下面](#中文说明)

---

- **模型裁决先行**：先由风险分决定哪些格子必须人工看，其余自动采纳；人工只看存疑格，且只回答「对/错」。

## Why a review screen and not another OCR model

Recognition accuracy plateaus: two different readers on the same crops agreed on 91.4% of cells, and the better of the two readings only reached 83.8%. What moves the table is **which cells a human looks at**. SheetCheck is the interface for that decision — it shows the crop, the whole-page position and the other traits of the same plant, and records every decision as a line you can audit.

## What is in the box

| Path | What it is |
| --- | --- |
| `workbench/index.html` | The whole UI: one-cell-per-screen review, filters, risk-first queue, undo, keyboard + swipe, blind mode, TSV export, 中文/English switch. No build step, no framework. |
| `workbench/cut.html` | **Cut & read**: drop a photo, set the grid, click the cells you do not want, and read every remaining cell yourself — no OCR at all. |
| `workbench/serve.py` | Zero-dependency Python server: job API, decision log (`decisions.jsonl`), photo inbox, server-side TSV export. |
| `workbench/sw.js`, `manifest.webmanifest` | Installable PWA; network-first for code, cache-first for crops, so updates land immediately and offline review keeps working. |
| `configs/*.yaml` | Trait schemas for flax, soybean, rice, wheat, maize, cotton, rapeseed (field names, ranges, half-page layout). |
| `tools/make_demo_job.py` | Generates a synthetic field book (page images + crops + `job.js`) so you can try the workbench in one command. |

## Two ways to use it

**A. Review what an OCR front end produced.** Feed `job.js` with one entry per cell (`value` = OCR number, `conf` = its confidence, `risk` = optional score). The workbench shows the OCR reading, queues the cells by risk and records your decisions.

**B. Cut and read by hand, with no model at all.** Open `cut.html`, drop a page photo, set rows/columns/margins (the grid is previewed live), click away header or blank cells, and press *generate*. Every remaining cell becomes one crop and the workbench opens in **manual mode**: crop only, no OCR text, no confidence, nothing to anchor on. This is the cheapest way to build a gold-standard sheet — and the only way to get one for a crop you have not trained on.

Both modes run without a server: crops live in IndexedDB and decisions in `localStorage`. Run `serve.py` when you want the decision log on disk, LAN access from a phone, or photo intake.

## Bilingual UI

The `EN / 中` button switches the interface **and** the trait names: the seven crop schemas are mapped both ways (株高 ↔ Plant height, 单株果数 ↔ Capsules per plant, 茎粗 ↔ Stem diameter, …), so a Chinese field book is readable by an English-speaking collaborator without renaming columns. Language choice is remembered per browser.

## Quick start (demo)

```bash
git clone <this repo> && cd SheetCheck
pip install pillow            # only the demo generator needs it
python tools/make_demo_job.py  # writes workbench/job.js, crops/, thumbs/
cd workbench && python serve.py 8765
```

Open <http://127.0.0.1:8765/> on the same machine, or `http://<your-lan-ip>:8765/` on a phone in the same Wi-Fi. `start.bat` (Windows) and `start.sh` (macOS/Linux) do the last step for you. The demo page is also served at `/cut.html` — try *试用示例页* there to cut the synthetic page yourself.

## Using it on your own field book

1. Photograph each page; split it into upper/lower halves if the book has two blocks per page.
2. Fit the grid and cut one crop per cell (any OCR front end; PP-OCR is enough).
3. Emit `job.js` in the format below — one entry per cell, plus the full-page thumbnail for context.
4. Review, then export.

```js
window.KZ_JOB = {
  code: "flax-2026", crop: "flax",
  species: [{code: "flax", crop: "胡麻", n: 180}],
  pages: {"flax-001": {w: 1200, h: 1600}},           // page pixels, for the locator box
  items: [{
    id: "flax-001_lower_1_zhu_gao",
    code: "flax", species: "flax",
    page: "flax-001", pos: "upper", row: 1,          // pos: "upper" | "lower"
    field: "zhu_gao", label: "Plant height",
    value: 91,                                        // OCR number, or null if nothing was read
    ocr: "91", conf: 0.87, risk: 0.12,                // risk optional: any monotone score
    crop: "crops/flax-001_lower_1_zhu_gao.png",
    box: [120, 340, 260, 400],                        // x0,y0,x1,y1 on the page image
    context: {"Capsules per plant": "23", "Branch no.": "4"}
  }]
}
```

`value: null` marks a cell the recogniser could not read; `risk` is used by the **risk-first** queue when present, otherwise `1 − conf`.

## Review behaviour

- **One cell per screen**: crop, page position (`upper/lower · row`), the OCR reading, and the other traits of the same plant.
- **Decide**: `Enter` save & next · `Space` accept the OCR value · `→` skip · `←` previous · `Ctrl+Z` undo last decision · `o` copy the OCR reading into the box.
- **Queues**: all / low confidence / missing / **risk-first**, plus a species filter and *skip reviewed* (default on) so a second pass only visits what is left.
- **Never lose work**: decisions persist in `localStorage` and, when served over HTTP, in `decisions.jsonl`; a fresh browser merges the server log and resumes.
- **Export**: TSV of every cell with `status = done | skip | open`, plus species, OCR and confidence — opens directly in Excel.

## Server API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/job` | the job (`job.json`) |
| `GET /api/decisions` | full decision map, for cross-device resume |
| `POST /api/decision` | `{"id": "...", "value": 42}` records a decision; `{"id": "...", "remove": true}` undoes it |
| `GET /api/export` | TSV of all cells with status |
| `GET /api/status` | counts + whether the optional recognition backend is installed |
| `POST /api/upload?name=x.jpg` | drop a photo into `inbox/` for later recognition |

`serve.py` also picks up an optional `kz` package on `PYTHONPATH`; if present, uploaded photos are recognised in the background. The workbench works fully without it.

## License

MIT — see `LICENSE`. Citation: see `CITATION.cff`.

---

## 中文说明

**这个仓库只放"复核层"，不放数据。** 田野照片、标签表、模型权重、论文稿都不在这里。

它是做什么的：把"拍下来的田间记录本"变成"可以逐格裁决的表格"。一屏一格，左边是裁片、整页位置和同一株的其他性状，右边是队列和进度；每一格按 `Enter` 保存、按空格认可原值、`←/→` 前后跳、`Ctrl+Z` 撤销。队列可以按低置信、缺失、风险优先排序，支持按作物筛选、"只走未裁决"。

为什么不是又一个识别模型：在同一批裁片上，两个不同识别器的一致率是 91.4%，取两者较好者的上限只有 83.8%。真正决定表格质量的不是识别器，而是"人看哪一格"。所以这个工作台把复核当成分配问题来做。

两种用法：① **复核识别结果** —— 按 `job.js` 的字段一格一条喂进来，工作台显示 OCR 读数、按风险排队、记录你的裁决；② **切格 + 人工判读** —— 打开 `cut.html`，丢一张照片，调行列和边距，点掉表头空白格，生成后进入"只看裁片、不显示 OCR"的人工读数模式，完全不需要模型。手机端可"添加到主屏幕"当 App 用；界面上的 `EN / 中` 会把性状名一起切换（株高 ↔ Plant height）。

上手：`python tools/make_demo_job.py` 生成一个合成演示作业，`cd workbench && python serve.py 8765`，然后手机或电脑打开 `http://<本机IP>:8765/`。要接自己的数据，按上文 `job.js` 的字段一格一条生成即可。

协议 MIT。引用格式见 `CITATION.cff`。
