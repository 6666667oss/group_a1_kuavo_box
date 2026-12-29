"""仅供 --dashboard 使用的本机决策台，以及无需联网的单文件回放。"""
from __future__ import annotations

import json
import os
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _page(data=None):
    template = Path(__file__).with_suffix(".html")
    page = template.read_text(encoding="utf-8")
    for ext in ("css", "js"):
        page = page.replace(f"/*{ext}*/", template.with_suffix("."+ext).read_text(encoding="utf-8"))
    # JSON 永远只作数据读取，工单和日志中的 HTML 不能结束当前脚本标签。
    return page.replace("/*record*/", _json(data).replace("<", r"\u003c"))


def write_html(path: Path, payload: dict) -> None:
    """完整记录和前端资源内嵌在同一文件，离线打开时不请求本机服务。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_page(payload), encoding="utf-8")


class DecisionBoard:
    """局限于本机的只读状态快照，唯一输入为两处工作台的可用性。"""

    def __init__(self):
        self.url = ""
        self._server = None
        self._lock = threading.Lock()
        self._delivered = threading.Event()
        self._reset()

    def _reset(self):
        self._state = b"null"
        self._stations = set()
        self._pending = {}
        self._done = False
        self._delivered.clear()

    def publish(self, payload: dict) -> None:
        # 回合在同一进程内重开时，丢弃旧请求，保持网页地址不变。
        data = _json(payload).encode("utf-8")
        samples = payload.get("samples", [])
        done = bool(payload.get("done"))
        allowed = samples and not done and not samples[-1].get("reserved")
        with self._lock:
            if self._done and not done:
                self._reset()
            self._stations = {"ST-01", "ST-02"}.intersection(payload["stations"]) if allowed else set()
            self._state, self._done = data, done
            if not allowed:
                self._pending.clear()

    def take_updates(self) -> list[tuple[str, bool]]:
        """由仿真线程统一消费，发送端无法指定仿真时刻或机器人动作。"""
        with self._lock:
            updates = list(self._pending.items())
            self._pending.clear()
            return updates

    def start(self) -> str:
        if self._server is not None:
            return self.url
        self._reset()
        board = self
        route = "/" + secrets.token_urlsafe(24) + "/"
        html = _page().encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, data=b"", mime="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", mime + "; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.headers.get("Host") != urlsplit(board.url).netloc:
                    return self.reply(403)
                if self.path == route:
                    return self.reply(200, html, "text/html")
                if self.path != route + "data":
                    return self.reply(404)
                with board._lock:
                    data, done = board._state, board._done
                try:
                    self.reply(200, data)
                except (BrokenPipeError, ConnectionResetError):
                    return
                if done:
                    board._delivered.set()

            def do_POST(self):
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 256 or self.headers.get_content_type() != "application/json":
                        return self.reply(400)
                    self.connection.settimeout(2)
                    raw = self.rfile.read(size)
                    if self.path != route + "update":
                        return self.reply(404)
                    if (self.headers.get("Origin") != board.url.removesuffix(route)
                            or self.headers.get("Host") != urlsplit(board.url).netloc):
                        return self.reply(403)
                    msg = json.loads(raw)
                    if not isinstance(msg, dict) or set(msg) != {"station", "available"}:
                        return self.reply(400)
                    station, available = msg["station"], msg["available"]
                    if station not in ("ST-01", "ST-02") or type(available) is not bool:
                        return self.reply(400)
                except (ValueError, OSError, RecursionError):
                    return self.reply(400)
                with board._lock:
                    accepted = station in board._stations and station not in board._pending
                    if accepted:
                        board._pending[station] = available
                self.reply(202 if accepted else 409)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}{route}"
        self._thread = threading.Thread(target=self._server.serve_forever, args=(.05,), daemon=True)
        self._thread.start()
        print(f"[decision] {self.url}", flush=True)
        if os.environ.get("KUAVO_NO_BROWSER") != "1":
            webbrowser.open(self.url)
        return self.url

    def close(self) -> None:
        if self._server is None:
            return
        if self._done:
            self._delivered.wait(.6)
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        self._server = None
        self._reset()
