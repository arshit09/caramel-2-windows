"""Caramel-2's local web page: say one line, make a conversation between both voices, or speak live.

Modified from the original Caramel-2 web.py: the page itself is now page.html, with conversation and
live tabs, splitting long text, file names, deleting recordings, and animated blobs. The page opens
right away and shows that the model is loading.
"""

import argparse
import json
import queue
import re
import shutil
import sys
import threading
import time
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


def _running_caramel(port: int) -> bool:
    """True if Caramel-2 answers on the port, ready or still loading its model."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=3) as r:
            info = json.loads(r.read())
            return "device" in info or "loading" in info
    except Exception:
        return False


# Opened twice? Show the copy that is already running. This comes before importing PyTorch, which
# takes a while, so a second double-click on start.bat answers at once.
if __name__ == "__main__" and not any(a.startswith("--port") for a in sys.argv) and _running_caramel(7860):
    print("Caramel-2 is already running in another window: http://127.0.0.1:7860", flush=True)
    if "--open" in sys.argv:
        webbrowser.open("http://127.0.0.1:7860")
    sys.exit(0)

import numpy as np
import soundfile as sf
import torch

from caramel import OUT_DIR, SAMPLE_RATE, STYLES, VOICES, WEIGHTS, CaramelEngine, _master_audio

MAX_REQUEST_BYTES = 1_000_000
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}")

PAGE = Path(__file__).resolve().with_name("page.html")


def _rel_path(rel: str) -> Path:
    """A recording inside generations/, either 'name' or 'folder/name'. Nothing else is allowed."""
    rel = re.sub(r"\.wav$", "", str(rel).replace("\\", "/").strip(), flags=re.IGNORECASE)
    parts = rel.split("/")
    if not 1 <= len(parts) <= 2 or not all(NAME_RE.fullmatch(p) and ".." not in p for p in parts):
        raise ValueError(f"Can't use the file name {rel!r}. Use letters, numbers, spaces, - _ and .")
    return OUT_DIR.joinpath(*parts[:-1], parts[-1].strip() + ".wav")


def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    for n in range(2, 10000):
        p = path.with_name(f"{path.stem}_{n}.wav")
        if not p.exists():
            return p
    raise ValueError("Too many files with that name.")


def _list_generations():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(OUT_DIR.glob("*.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            info = sf.info(str(p))
            items.append({"name": p.name, "duration": info.duration, "modified": p.stat().st_mtime})
        except Exception:
            continue
    return items


def join_wavs(files, out_path: Path, gap: float) -> float:
    """Join recordings with a short silence between them. Returns the length in seconds."""
    silence = np.zeros(int(SAMPLE_RATE * gap), dtype=np.float32)
    parts = []
    for i, f in enumerate(files):
        audio, rate = sf.read(str(f), dtype="float32")
        if rate != SAMPLE_RATE:
            raise ValueError(f"{f.name} is {rate} Hz, not {SAMPLE_RATE}")
        parts.append(audio)
        if i < len(files) - 1 and len(silence):
            parts.append(silence)
    audio = np.concatenate(parts)
    sf.write(str(out_path), audio, SAMPLE_RATE, subtype="PCM_24")
    return len(audio) / SAMPLE_RATE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, mime: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, "application/json", json.dumps(obj).encode("utf-8"))

    def _run(self, fn, *args, **kwargs):
        # One thread loads and runs the model, so requests take turns.
        return self.server.model.submit(fn, *args, **kwargs).result()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())  # read each time, so edits show on reload
        elif path == "/api/list":
            self._json(200, {"items": _list_generations()})
        elif path == "/api/info":
            self._json(200, self.server.info)
        elif path.startswith("/generations/"):
            try:
                f = _rel_path(unquote(path[len("/generations/"):]))
            except ValueError:
                return self.send_error(404)
            if f.is_file():
                self._send(200, "audio/wav", f.read_bytes())
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._from_local_page():
            return self._json(403, {"error": "Use the local page."})
        routes = {"/api/generate": self.api_generate, "/api/join": self.api_join,
                  "/api/delete": self.api_delete, "/api/stream": self.api_stream}
        if self.path not in routes:
            return self._json(404, {"error": "Not found"})
        if self.server.engine is None and self.path in ("/api/generate", "/api/stream"):
            return self._json(503, {"error": "The model is still loading. Try again in a moment."})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= MAX_REQUEST_BYTES:
                raise ValueError("The request is empty or too long.")
            req = json.loads(self.rfile.read(n))
            result = routes[self.path](req)
            if result is not None:
                self._json(200, result)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            self._json(400, {"error": str(exc)})

    @staticmethod
    def _voice_style(req):
        voice = req.get("voice", VOICES[0])
        style = req.get("style", "normal")
        if voice not in VOICES:
            raise ValueError(f"Unknown voice {voice!r}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}")
        return voice, style

    def api_generate(self, req):
        text = str(req.get("text", "")).strip()
        if not text:
            raise ValueError("There is no text to speak.")
        voice, style = self._voice_style(req)
        out = None
        if req.get("output"):
            out = _rel_path(req["output"])
            if out.parent == OUT_DIR:
                out = _unique(out)  # don't overwrite a recording; lines inside a folder are replaced
        path, duration, elapsed = self._run(
            self.server.engine.generate, text, voice=voice, style=style,
            seed=int(req.get("seed", 697)), steps=int(req.get("steps", 16)),
            schedule=req.get("schedule", "cosine125_180"), best_of=max(1, min(4, int(req.get("best_of", 4)))),
            output=out,
        )
        return {"name": path.relative_to(OUT_DIR).as_posix(), "duration": duration, "elapsed": elapsed}

    def api_join(self, req):
        files = [_rel_path(f) for f in req.get("files", [])]
        if not files:
            raise ValueError("Nothing to join.")
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            raise ValueError(f"Missing: {', '.join(missing)}")
        out = _rel_path(req.get("name", ""))
        if out.parent != OUT_DIR:
            raise ValueError("The joined recording goes straight into generations/.")
        gap = max(0.0, min(3.0, float(req.get("gap", 0.25))))
        duration = join_wavs(files, out, gap)
        return {"name": out.name, "duration": duration}

    def api_delete(self, req):
        f = _rel_path(req.get("name", ""))
        if f.parent != OUT_DIR:
            raise ValueError("Only recordings in the list can be deleted.")
        f.unlink(missing_ok=True)
        folder = OUT_DIR / f.stem  # the lines of a conversation, or the pieces of a long text
        if folder.is_dir() and all(p.suffix in (".wav", ".json") for p in folder.iterdir()):
            shutil.rmtree(folder)
        return {"deleted": f.name}

    def api_stream(self, req):
        text = str(req.get("text", "")).strip()
        if not text:
            raise ValueError("There is no text to speak.")
        voice, style = self._voice_style(req)
        seed = int(req.get("seed", 697))
        out = _unique(OUT_DIR / f"live_{voice.replace('caramel-2-', '')}_{time.strftime('%Y%m%d_%H%M%S')}.wav")
        chunks: "queue.Queue" = queue.Queue()

        def work():
            made = []
            try:
                for chunk in self.server.engine.stream(text, voice, style=style, seed=seed):
                    made.append(chunk)
                    chunks.put(chunk)
                if made:
                    OUT_DIR.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out), _master_audio(np.concatenate(made)), SAMPLE_RATE, subtype="PCM_24")
                chunks.put(("done", None))
            except Exception as exc:
                chunks.put(("error", str(exc)))

        self.server.model.submit(work)
        item = chunks.get()
        if isinstance(item, tuple):
            raise ValueError(item[1] or "Nothing was generated.")
        # No Content-Length: the audio ends when the connection closes.
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("X-Caramel-File", out.name)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while not isinstance(item, tuple):
                self.wfile.write(np.asarray(item, dtype="<f4").tobytes())
                self.wfile.flush()
                item = chunks.get()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the page pressed stop; the model finishes the line and saves it
        return None

    def _from_local_page(self):
        # Other websites must not be able to use the model.
        host = self.headers.get("Host")
        port = self.server.server_port
        return (host in (f"127.0.0.1:{port}", f"localhost:{port}")
                and self.headers.get("Origin") in (None, f"http://{host}")
                and self.headers.get_content_type() == "application/json")


def _device_info(engine: CaramelEngine) -> dict:
    if engine.device.type == "cuda":
        name = torch.cuda.get_device_name(engine.device)
    else:
        name = "the CPU (slow; an NVIDIA GPU is much faster)"
    return {"device": name, "folder": str(OUT_DIR)}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse lets a second server share a port that is already taken
    allow_reuse_address = sys.platform != "win32"

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], ConnectionError):
            return  # the page was closed or reloaded mid-answer; nothing to report
        super().handle_error(request, client_address)


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 local web interface.")
    parser.add_argument("--port", type=int, help="Port to use (default: the first free one from 7860).")
    parser.add_argument("--open", action="store_true", help="Open the page in the browser.")
    args = parser.parse_args()

    if not (WEIGHTS / "model.safetensors").exists():
        parser.error(f"the model isn't in {WEIGHTS}. Run start.bat, or see README.md for the download command.")

    server, last_error = None, None
    for port in ([args.port] if args.port else range(7860, 7880)):
        try:
            server = Server(("127.0.0.1", port), Handler)
            break
        except OSError as exc:
            last_error = exc
    if server is None:
        parser.error(f"can't open a port ({last_error}). Try another one with --port.")

    # The page works while the model loads: it shows that it's loading and waits.
    server.engine = None
    server.info = {"loading": True, "folder": str(OUT_DIR)}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Loading Caramel-2. The page is at {url}", flush=True)
    if args.open:
        webbrowser.open(url)

    t0 = time.perf_counter()
    model = ThreadPoolExecutor(max_workers=1)
    try:
        engine = model.submit(CaramelEngine).result()
    except Exception as exc:
        server.info = {"error": f"The model didn't load: {exc}", "folder": str(OUT_DIR)}
        raise
    server.model = model
    server.engine = engine
    server.info = _device_info(engine)
    print(f"Ready in {time.perf_counter() - t0:.1f}s on {server.info['device']}.", flush=True)
    print("Keep this window open while you use the page. Close it (or press Ctrl+C) to stop.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
