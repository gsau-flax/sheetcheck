# -*- coding: utf-8 -*-
"""第二读：用我们自己训练的 CTC 数字模型对每格裁片再读一遍。

用途：与 RapidOCR 的读数比对——
  一致 → 两路互证，人工可以更放心
  不一致 → 强制送人工，并在界面给出「另读 xx」一键采纳

模型与预处理与论文实验完全一致（48x192，墨迹归一），不重新训练。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image

import os

OCR_ROOT = Path(os.environ.get("KZ_OCR_ROOT", r"F:\胡麻考种\ocr"))
MODEL = Path(os.environ.get("KZ_CTC_MODEL", OCR_ROOT / "data" / "ctc_best_bilstm_full.pt"))
ARCH = "bilstm"

_lock = threading.Lock()
_model = None
_tctc = None
_error = ""


def _load():
    global _model, _tctc, _error
    if _model is not None or _error:
        return _model
    try:
        if str(OCR_ROOT) not in sys.path:
            sys.path.insert(0, str(OCR_ROOT))
        spec = importlib.util.spec_from_file_location("tctc", OCR_ROOT / "tools" / "train_ctc.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        import torch
        m = mod.make_model(ARCH)
        m.load_state_dict(torch.load(MODEL, map_location="cpu"))
        m.eval()
        _tctc, _model = mod, m
    except Exception as e:  # 模型缺失/依赖不全时静默降级，不影响主流程
        _error = "%s: %s" % (type(e).__name__, e)
        _model = None
    return _model


def available() -> bool:
    return _load() is not None


def _prep(img: Image.Image) -> np.ndarray:
    H, W = _tctc.H, _tctc.W
    b = 255 - np.asarray(img.convert("L"), dtype=np.uint8)
    if b.shape[0] != H:
        import cv2
        b = cv2.resize(b, (max(8, int(round(b.shape[1] * H / max(1, b.shape[0])))), H),
                       interpolation=cv2.INTER_AREA)
    if b.shape[1] > W:
        import cv2
        b = cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.uint8)
    out[:, : b.shape[1]] = b.astype(np.uint8)
    return out


def read_paths(paths, batch: int = 32, root: Path | None = None):
    """返回与 paths 等长的列表，每项是数字字符串或 None。"""
    model = _load()
    if model is None:
        return [None] * len(paths)
    import torch
    out = []
    with _lock, torch.no_grad():
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            arrs, keep = [], []
            for j, p in enumerate(chunk):
                fp = Path(p)
                if root is not None and not fp.is_absolute():
                    fp = root / fp
                try:
                    arrs.append(_prep(Image.open(fp)))
                    keep.append(j)
                except Exception:
                    continue
            res = [None] * len(chunk)
            if arrs:
                x = torch.from_numpy(np.array(arrs, "uint8"))[:, None].float().div_(255.0)
                preds = _tctc.decode(model(x))
                for j, t in zip(keep, preds):
                    t = (t or "").strip()
                    res[j] = t if t.isdigit() else None
            out.extend(res)
    return out


def annotate(items, root: Path | None = None, hi: float = 0.99, lo: float = 0.90, adjust: bool = False):
    """给 items 写入 second / second_state，并按「二读」调整送审。

    规则（在 7 页人工真值上分桶标定过）：
      conf>=hi(0.99)：RapidOCR 已经很确定，二读只做提示，不改送审
      lo<=conf<hi   ：两路一致 → 可以放心自动采纳；不一致 → 必然送人工
      conf<lo       ：本来就要送人工，二读作为界面上的另一个候选值
    """
    paths = [it.get("crop") or "" for it in items]
    reads = read_paths(paths, root=root)
    n_dis = n_same = n_none = 0
    for it, rd in zip(items, reads):
        it["second"] = rd
        conf = float(it.get("conf") or 0)
        if rd is None or it.get("value") is None:
            it["second_state"] = "none"
            n_none += 1
            continue
        same = str(int(float(it["value"]))) == rd
        it["second_state"] = "same" if same else "diff"
        if same:
            n_same += 1
            if adjust and conf >= lo and (it.get("risk") or 0) >= 0.05 and it.get("risk_why") in ("", "conf", None):
                it["risk"], it["risk_why"] = 0.03, ""      # 两路互证，低置信不再是问题
        else:
            n_dis += 1
            if adjust and conf < hi and (it.get("risk") or 0) < 0.6:
                it["risk"], it["risk_why"] = 0.6, "disagree"
    return dict(same=n_same, diff=n_dis, none=n_none, err=_error)
