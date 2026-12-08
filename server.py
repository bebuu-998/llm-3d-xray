import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

from xray_engine import LLMXRayEngine

ROOT = Path(__file__).parent
STATIC_INDEX = ROOT / "static" / "index.html"

engine: LLMXRayEngine = None  # type: ignore
clients: Set[WebSocket] = set()
main_loop: asyncio.AbstractEventLoop = None  # type: ignore
boot_status: str = "INITIALIZING..."
boot_ready: bool = False
boot_error: str = ""
gen_thread: threading.Thread | None = None
_opts = {"gpu": True, "port": 8790, "open_browser": True}


def broadcast(payload: dict) -> None:
    if main_loop is None or not clients:
        return
    msg = json.dumps(payload)
    for ws in list(clients):
        asyncio.run_coroutine_threadsafe(_safe_send(ws, msg), main_loop)


async def _safe_send(ws: WebSocket, msg: str) -> None:
    try:
        await ws.send_text(msg)
    except Exception:
        clients.discard(ws)


def _bg_load() -> None:
    global boot_status, boot_ready, boot_error
    try:
        def on_prog(txt: str):
            global boot_status
            boot_status = txt
            print(f"[BOOT] {txt}", flush=True)
            broadcast({"type": "boot", "ready": False, "status": txt})

        engine.load(progress_cb=on_prog)
        boot_ready = True
        boot_status = f"READY // {engine.device_label}"
        broadcast({
            "type": "boot",
            "ready": True,
            "status": boot_status,
            "device": engine.device_label,
            "num_layers": engine.num_layers,
        })
    except Exception as e:
        boot_error = str(e)
        boot_status = f"ERROR: {e}"
        print(f"[BOOT ERROR] {e}", flush=True)
        broadcast({"type": "boot_error", "error": str(e)})


def _run_gen(prompt: str, max_tokens: int, temperature: float) -> None:
    try:
        broadcast({"type": "gen_start", "prompt": prompt})
        for ev in engine.generate_stream(prompt=prompt, max_tokens=max_tokens, temperature=temperature):
            broadcast(ev)
    except Exception as e:
        broadcast({"type": "error", "error": str(e)})


def _open_app_window(url: str) -> None:
    time.sleep(1.0)
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for exe in candidates:
        if os.path.exists(exe):
            try:
                subprocess.Popen(
                    [exe, f"--app={url}", "--window-size=1440,860"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
    import webbrowser
    webbrowser.open(url)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global main_loop
    main_loop = asyncio.get_running_loop()
    threading.Thread(target=_bg_load, daemon=True).start()
    if _opts["open_browser"]:
        threading.Thread(target=_open_app_window, args=(f"http://127.0.0.1:{_opts['port']}",), daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(str(STATIC_INDEX))


@app.get("/api/health")
async def health():
    return JSONResponse({
        "ready": boot_ready,
        "status": boot_status,
        "error": boot_error,
        "device": engine.device_label if boot_ready else None,
        "num_layers": engine.num_layers if boot_ready else 28,
    })


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    global gen_thread
    await ws.accept()
    clients.add(ws)
    try:
        await ws.send_text(json.dumps({
            "type": "boot",
            "ready": boot_ready,
            "status": boot_status,
            "error": boot_error,
            "device": engine.device_label if boot_ready else "",
            "num_layers": engine.num_layers if boot_ready else 28,
        }))
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            act = data.get("action")
            if not boot_ready:
                continue
            if act == "generate":
                prompt = (data.get("prompt") or "").strip()
                if not prompt:
                    continue
                if engine.generating:
                    engine.stop()
                    if gen_thread and gen_thread.is_alive():
                        gen_thread.join(timeout=2.0)
                gen_thread = threading.Thread(
                    target=_run_gen,
                    args=(prompt, int(data.get("max_tokens", 160)), float(data.get("temperature", 0.55))),
                    daemon=True,
                )
                gen_thread.start()
            elif act == "stop":
                engine.stop()
    except (WebSocketDisconnect, Exception):
        clients.discard(ws)


def main():
    global engine
    parser = argparse.ArgumentParser(description="LLM 3D X-Ray — Live 28-Layer Brain Visualizer")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    _opts["gpu"] = args.device == "gpu"
    _opts["port"] = args.port
    _opts["open_browser"] = not args.no_browser
    engine = LLMXRayEngine(prefer_gpu=(args.device == "gpu"))

    print(f"LLM 3D X-RAY -> http://127.0.0.1:{args.port} (preferred={args.device.upper()})", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
