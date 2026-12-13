"""考种核查 · 本地服务（零依赖，电脑/手机同一 Wi-Fi 均可打开）

接口：
  GET  /api/job        当前任务包（items/pages/species）
  GET  /api/decisions  全量裁决 {id: value}，用于跨设备续做
  POST /api/decision   记录一格裁决 {id, value}；{id, remove:true} 撤销
  GET  /api/status     进度与后端状态 {done, pending, queued, backend, inbox}
  POST /api/upload     原始字节流收照片，存 inbox/，md5 去重
  GET  /api/export     导出 TSV（全部格 + status: done/skip/open）
静态文件从本目录直出。
"""
import hashlib
import http.server
import importlib.util
import json
import os
import socket
import socketserver
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
ROOT = Path(__file__).resolve().parent
INBOX = ROOT / "inbox"
DECISIONS = ROOT / "decisions.jsonl"
JOB_JSON = ROOT / "job.json"

INBOX.mkdir(exist_ok=True)
_lock = threading.Lock()

try:
    BACKEND = importlib.util.find_spec("kz") is not None
except Exception:
    BACKEND = False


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
                "pending": 0, "queued": 0 if BACKEND else len(inbox),
                "inbox": len(inbox), "backend": BACKEND,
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
            data = self._body()
            if not data:
                return self._json({"ok": False, "err": "empty"}, 400)
            if len(data) > 40 * 1024 * 1024:
                return self._json({"ok": False, "err": "too large"}, 413)
            h = hashlib.md5(data).hexdigest()[:10]
            ext = os.path.splitext(name)[1].lower() or ".jpg"
            dst = INBOX / (h + ext)
            with _lock:
                if dst.exists():
                    return self._json({"ok": True, "file": dst.name, "dup": True,
                                       "backend": BACKEND})
                dst.write_bytes(data)
            return self._json({"ok": True, "file": dst.name, "dup": False,
                               "bytes": len(data), "backend": BACKEND})

        return self._json({"ok": False, "err": "no route"}, 404)


if __name__ == "__main__":
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("0.0.0.0", PORT), H) as s:
        print("本机：  http://127.0.0.1:%d/" % PORT)
        print("手机：  http://%s:%d/   （同一 Wi-Fi）" % (lan_ip(), PORT))
        print("识别后端 kz：%s" % ("已安装" if BACKEND else "未安装（照片入 inbox 排队）"))
        s.serve_forever()
