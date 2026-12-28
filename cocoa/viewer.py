"""Showing projects in the browser with bigclust, without uploading them."""

import re
import tempfile
import threading
import webbrowser

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import unquote
from urllib.request import urlopen

from .project import Project
from .storage import save

SITE = "https://flyconnectome.github.io/bigclust-web/"
_SERVERS = []


def show(project: Project, path: str | Path | None = None, *, browser: bool = True, **settings) -> str:
    """Open a project in the browser. Returns the address.

    Args:
        project: What to show.
        path: A folder with the project, if it was saved before.
        browser: Whether to open the browser. Otherwise, only the address is returned.
        **settings: For saving to a temporary folder. See `cocoa.storage.save`.
    """
    if path is None:
        folder = Path(tempfile.mkdtemp(prefix="cocoa_")) / "project"
        save(project, folder, **{"name": "cocoa", **settings})
    else:
        if settings:
            raise ValueError("Settings are for saving, so use them with `save` if you give a `path`.")
        folder = Path(path).expanduser()
        if not (folder / "info").is_file():
            raise FileNotFoundError(f"There is no project in {folder}. Save it there first.")
    server = serve(folder)
    host = f"http://127.0.0.1:{server.server_port}"
    address = f"{host}/#from={host}/project/"
    if browser:
        webbrowser.open(address)
    return address


def serve(folder: Path) -> ThreadingHTTPServer:
    """Serve bigclust and one project to this computer only, until Python ends."""
    handler = type("Handler", (_Handler,), {"folder": folder.resolve(), "site": {}})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _SERVERS.append(server)
    return server


class _Handler(BaseHTTPRequestHandler):
    """The website comes from the internet, and the project from the folder.

    Both have the same address, as browsers restrict what a website can read from elsewhere.
    """

    protocol_version = "HTTP/1.1"
    folder: Path
    site: dict

    def do_GET(self):
        # Other websites could reach this server under a name of theirs, and read the project
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self._answer(403, b"")
        path = unquote(self.path.split("?")[0])
        if path.startswith("/project/"):
            return self._file(path.removeprefix("/project/"))
        path = path.lstrip("/")
        if not re.fullmatch(r"[\w./-]*", path) or ".." in path:
            return self._answer(404, b"")
        if path not in self.site:
            try:
                with urlopen(SITE + path, timeout=30) as r:
                    self.site[path] = r.read(), r.headers.get("Content-Type", "")
            except URLError as e:
                status = getattr(e, "code", 502)
                return self._answer(status, f"bigclust could not be loaded: {e}".encode(), "text/plain")
        self._answer(200, *self.site[path])

    do_HEAD = do_GET

    def _file(self, name):
        file = (self.folder / name).resolve()
        if not file.is_relative_to(self.folder) or not file.is_file():
            return self._answer(404, b"")
        size = file.stat().st_size
        wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        start, end = 0, size
        if wanted and any(wanted.groups()):
            a, b = wanted.groups()
            start, end = (int(a), min(int(b) + 1, size) if b else size) if a else (max(size - int(b), 0), size)
            if start >= end:
                return self._answer(416, b"", extra={"Content-Range": f"bytes */{size}"})
        extra = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
        if wanted:
            extra["Content-Range"] = f"bytes {start}-{end - 1}/{size}"
        self._start(206 if wanted else 200, end - start, "application/octet-stream", extra)
        if self.command == "HEAD":
            return
        with file.open("rb") as f:
            f.seek(start)
            left = end - start
            while left and (part := f.read(min(left, 1 << 20))):
                self.wfile.write(part)
                left -= len(part)

    def _start(self, status, length, kind, extra=None):
        self.send_response(status)
        self.send_header("Content-Length", str(length))
        if kind:
            self.send_header("Content-Type", kind)
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()

    def _answer(self, status, body, kind="", extra=None):
        self._start(status, len(body), kind, extra)
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, *args):
        pass
