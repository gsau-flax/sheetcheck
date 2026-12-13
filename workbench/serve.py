"""考种核查 · 本地服务（零依赖，电脑/手机同一 Wi-Fi 均可打开）

接口：
  GET  /api/job        当前任务包（items/pages/species）
  POST /api/decision   记录一格人工裁决 {id, value}，落盘 decisions.jsonl
  GET  /api/status     进度与后端状态 {done, pending, queued, backend, inbox}
  POST /api/upload     原始字节流收照片，存 inbox/，md5 去重
  GET  /api/export     导出 TSV（items + 已裁决）
静态文件从本目录直出。
"""
import hashlib
import http.server
import importlib.util
import json
import os
import queue
import socket
import socketserver
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
ROOT = Path(__file__).resolve().parent
INBOX = ROOT / "inbox"
DECISIONS = ROOT / "decisions.jsonl"
JOB_JSON = ROOT / "job.json"

INBOX.mkdir(exist_ok=True)
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)
CFG_DIR = ROOT.parent / "configs"
JOBS = ROOT / "job.js"
_lock = threading.Lock()
_proc_q = queue.Queue()
_cfgs = {}

try:
    BACKEND = importlib.util.find_spec("kz") is not None
except Exception:
    BACKEND = False

if BACKEND:
    sys.path.insert(0, str(ROOT.parent / "ocr"))


def crop_cfg(code: str):
    """按作物代码取配置，配置只在第一次加载。"""
    code = code if (CFG_DIR / ("%s.yaml" % code)).exists() else "flax"
    if code not in _cfgs:
        from kz import config as kzconfig
        _cfgs[code] = kzconfig.load(str(CFG_DIR / ("%s.yaml" % code)))
    return _cfgs[code]


def process_upload(photo, pid: str, code: str) -> int:
    """识别一页、切出存疑格，并合进当前作业包。返回该页格子数。"""
    from PIL import Image
    from kz.pipeline import process_page

    cfg = crop_cfg(code)
    pr = process_page(cfg, photo, pid)
    im = Image.open(photo).convert("RGB")
    W, H = im.size
    scale = 760.0 / max(W, 1)
    thumb = im.resize((760, max(1, int(H * scale))), Image.LANCZOS)
    (ROOT / "thumbs").mkdir(exist_ok=True)
    thumb.save(ROOT / "thumbs" / ("%s.jpg" % pid), quality=82)

    (ROOT / "crops").mkdir(exist_ok=True)
    labels = {f.key: f.label for f in cfg.fields}
    boxes = {(g["pos"], g["row"], g["col"]): (g["x0"], g["y0"], g["x1"], g["y1"])
             for g in pr.grid}
    rows = {}
    for rec in pr.records:
        rows.setdefault((rec.pos, rec.row), {})[rec.field] = rec.text or ""

    items = []
    for rec in pr.records:
        box = boxes.get((rec.pos, rec.row - 1, rec.col)) or boxes.get((rec.pos, rec.row, rec.col))
        cid = "%s_%s_%s_%s" % (pid, rec.pos, rec.row, rec.field)
        rel = ""
        if box:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, max(x1, x0 + 4)), min(H, max(y1, y0 + 4))
            im.crop((x0, y0, x1, y1)).save(ROOT / "crops" / ("%s.jpg" % cid), quality=90)
            rel = "crops/%s.jpg" % cid
        ctx = {labels.get(k, k): v for k, v in rows.get((rec.pos, rec.row), {}).items() if k != rec.field}
        items.append(dict(
            id=cid, page=pid, pos=rec.pos, row=rec.row, field=rec.field,
            label=labels.get(rec.field, rec.field), ocr=rec.text,
            value=rec.value, conf=round(float(rec.conf), 3), crop=rel,
            box=[round(v * scale, 1) for v in box] if box else None,
            context=ctx, species=cfg.crop, code=cfg.code,
        ))

    # 第二读：用自己训的 CTC 数字模型复核一遍；两路不一致的格直接进送审
    try:
        import second_read
        st = second_read.annotate(items, root=ROOT)
        (ROOT / "upload_log.txt").open("a", encoding="utf-8").write(
            "%s second_read %s\n" % (pid, st))
    except Exception:
        (ROOT / "upload_errors.log").open("a", encoding="utf-8").write(
            "%s second_read failed\n%s\n" % (pid, traceback.format_exc()))

    with _lock:
        job = load_job()
        if not job.get("items"):
            job = dict(crop=cfg.crop, code=cfg.code, species=cfg.crop,
                       fields=[dict(key=f.key, label=f.label) for f in cfg.fields],
                       pages={}, items=[])
        job.setdefault("pages", {})[pid] = dict(w=760, h=thumb.height,
                                                skew=0.0, rot=0, flipped=False)
        job["items"] = [it for it in job["items"] if it.get("page") != pid] + items
        job["items"].sort(key=lambda d: (d.get("page", ""), d.get("pos", ""), d.get("row", 0)))
        JOB_JSON.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        JOBS.write_text("window.KZ_JOB=" + json.dumps(job, ensure_ascii=False) + ";", encoding="utf-8")
        for f in (ROOT / "uploads").glob(pid + ".*"):
            pass
    return len(items)


def _worker():
    while True:
        photo, pid, code = _proc_q.get()
        try:
            n = process_upload(photo, pid, code)
            with _lock:
                (ROOT / "upload_log.txt").open("a", encoding="utf-8").write(
                    "%s\t%s\t%s\t%d cells\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), pid, code, n))
        except Exception:
            (ROOT / "upload_errors.log").open("a", encoding="utf-8").write(
                "%s\t%s\n%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), pid, traceback.format_exc()))
        finally:
            _proc_q.task_done()


if BACKEND:
    threading.Thread(target=_worker, daemon=True).start()


def load_job():
    try:
        return json.loads(JOB_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {"code": "multi", "items": [], "pages": [], "species": []}


def read_decisions():
    out = {}
    if DECISIONS.exists():
        for line in DECISIONS.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if d.get("remove"):
                    out.pop(d.get("id"), None)
                else:
                    out[d.get("id")] = d.get("value")
            except Exception:
                pass
    return out


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


class H(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _text(self, s, code=200):
        body = s.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/job":
            return self._json(load_job())
        if p == "/api/status":
            done = read_decisions()
            job = load_job()
            inbox = [f for f in INBOX.iterdir() if f.is_file()] if INBOX.exists() else []
            return self._json({
                "done": len(done), "total": len(job.get("items") or []),
                "pending": _proc_q.qsize(), "queued": len(inbox),
                "inbox": len(inbox), "backend": BACKEND,
                "processing": _proc_q.qsize(),
                "pages": len(job.get("pages") or {}),
                "code": job.get("code", ""), "crop": job.get("crop", ""),
            })
        if p == "/api/decisions":
            return self._json(read_decisions())
        if p == "/api/export":
            job = load_job()
            done = read_decisions()
            lines = ["species\tpage\tpos\trow\tfield\tocr\tfinal\tstatus\tconf"]
            for it in job.get("items") or []:
                has = it["id"] in done
                v = done.get(it["id"])
                lines.append("\t".join([str(it.get("code", "")), str(it.get("page", "")),
                                        str(it.get("pos", "")), str(it.get("row", "")),
                                        str(it.get("field", "")), str(it.get("ocr", "")),
                                        "" if (not has or v is None) else str(v),
                                        ("skip" if v is None else "done") if has else "open",
                                        "" if it.get("conf") is None else str(it.get("conf"))]))
            return self._text("\n".join(lines))
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        p, q = u.path, parse_qs(u.query)

        if p == "/api/decision":
            try:
                d = json.loads(self._body().decode("utf-8") or "{}")
            except Exception:
                return self._json({"ok": False, "err": "bad json"}, 400)
            if not d.get("id"):
                return self._json({"ok": False, "err": "no id"}, 400)
            rec = {"id": d["id"], "value": d.get("value"),
                   "t": time.strftime("%Y-%m-%d %H:%M:%S")}
            if d.get("remove"):
                rec = {"id": d["id"], "remove": True,
                       "t": time.strftime("%Y-%m-%d %H:%M:%S")}
            with _lock:
                with DECISIONS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return self._json({"ok": True})

        if p == "/api/upload":
            name = unquote((q.get("name") or ["photo.jpg"])[0])
            code = (q.get("code") or ["flax"])[0]
            data = self._body()
            if not data:
                return self._json({"ok": False, "err": "empty"}, 400)
            if len(data) > 40 * 1024 * 1024:
                return self._json({"ok": False, "err": "too large"}, 413)
            h = hashlib.md5(data).hexdigest()[:10]
            ext = os.path.splitext(name)[1].lower() or ".jpg"
            dst = UPLOADS / (h + ext)
            pid = "u" + h
            with _lock:
                job = load_job()
                already = pid in (job.get("pages") or {})
                if not dst.exists():
                    dst.write_bytes(data)
            if already:
                return self._json({"ok": True, "file": dst.name, "dup": True,
                                   "page": pid, "backend": BACKEND, "queued": False})
            if not BACKEND:
                (INBOX / (h + ext)).write_bytes(data)
                return self._json({"ok": True, "file": dst.name, "page": pid,
                                   "backend": False, "queued": False})
            _proc_q.put((dst, pid, code))
            return self._json({"ok": True, "file": dst.name, "page": pid,
                               "bytes": len(data), "backend": True, "queued": True,
                               "queue": _proc_q.qsize()})

        return self._json({"ok": False, "err": "no route"}, 404)


if __name__ == "__main__":
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("0.0.0.0", PORT), H) as s:
        print("本机：  http://127.0.0.1:%d/" % PORT)
        print("手机：  http://%s:%d/   （同一 Wi-Fi）" % (lan_ip(), PORT))
        print("识别后端 kz：%s" % ("已安装" if BACKEND else "未安装（照片入 inbox 排队）"))
        s.serve_forever()
