"""
Shapeshot - turn any picture into a 3D model, locally on your own GPU.

Run with start.bat (or: python app.py). Opens http://127.0.0.1:7861
Set SHAPESHOT_FAKE=1 to try the app without the AI (stand-in shapes).
"""
from __future__ import annotations

import io
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Keep all downloaded AI models inside the app folder.
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "huggingface"))
os.environ.setdefault("U2NET_HOME", str(ROOT / "models" / "rembg"))

from flask import Flask, abort, jsonify, request, send_from_directory  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import mesh_tools as mt  # noqa: E402
import phone  # noqa: E402
from engine import FakeEngine, TripoEngine  # noqa: E402

OUT = ROOT / "outputs"
WEB = ROOT / "web"
OUT.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
app.register_blueprint(phone.bp)
app.before_request(phone.guard)

FAKE = os.environ.get("SHAPESHOT_FAKE") == "1"
engine = FakeEngine() if FAKE else TripoEngine()
status = {"state": "loading", "message": "Starting up...", "error": None}

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
work_q: "queue.Queue[tuple]" = queue.Queue()
ID_RE = re.compile(r"^[\w\-]+$")


# ------------------------------------------------------------------ helpers
def slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return (s or "model")[:32]


def safe_dir(model_id: str) -> Path:
    if not ID_RE.match(model_id or ""):
        abort(400)
    d = OUT / model_id
    if not d.is_dir():
        abort(404)
    return d


def update(job_id: str, **kw):
    with jobs_lock:
        jobs[job_id].update(kw)


def file_entry(model_id: str, p: Path) -> dict:
    rel = p.relative_to(OUT / model_id).as_posix()
    return {"name": p.name, "url": f"/files/{model_id}/{rel}", "size": p.stat().st_size}


def summary(model_id: str) -> dict:
    d = OUT / model_id
    meta = json.loads((d / "meta.json").read_text())
    exports = sorted((d / "exports").glob("*")) if (d / "exports").is_dir() else []
    v = int((d / "preview.glb").stat().st_mtime)
    return {
        **meta,
        "id": model_id,
        "cutout_url": f"/files/{model_id}/cutout.png?v={v}",
        "input_url": f"/files/{model_id}/input.png?v={v}",
        "preview_url": f"/files/{model_id}/preview.glb?v={v}",
        "can_bake": (d / "scene_code.pt").exists(),
        "exports": [file_entry(model_id, p) for p in exports],
    }


# ------------------------------------------------------------------- jobs
def run_generate(job_id: str, img_bytes: bytes, filename: str, opts: dict):
    pct = {"v": 5}

    def stage(msg, at=None):
        pct["v"] = at if at is not None else min(pct["v"] + 15, 85)
        update(job_id, stage=msg, progress=pct["v"])

    stage("Reading picture...", 5)
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes)))
    name = slug(Path(filename).stem)
    model_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    d = OUT / model_id
    d.mkdir(parents=True, exist_ok=True)
    image.save(d / "original.png")

    stage("Cutting out the subject..." if opts["remove_bg"] else "Preparing picture...", 12)
    cut, model_in = engine.preprocess(image, opts["remove_bg"], opts["fg_ratio"])
    cut.save(d / "cutout.png")
    model_in.save(d / "input.png")

    stage("AI is imagining the 3D shape...", 25)
    t0 = time.time()
    raw, code = engine.generate(model_in, opts["resolution"], progress=lambda m: stage(m))
    gen_secs = round(time.time() - t0, 1)

    stage("Cleaning up the mesh...", 88)
    raw.export(d / "raw.ply")
    if code is not None:
        import torch
        torch.save(code, d / "scene_code.pt")
    clean = mt.clean(raw, opts["remove_floaters"], opts["smooth"])
    clean.export(d / "clean.ply")
    st = mt.export_preview(clean, d / "preview.glb")

    meta = {"name": name, "created": time.strftime("%Y-%m-%d %H:%M"), "options": opts,
            "stats": st, "seconds": gen_secs, "engine": engine.name}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    update(job_id, result=summary(model_id), stage="Done!", progress=100)


def run_export(job_id: str, model_id: str, kind: str, opts: dict):
    d = OUT / model_id
    meta = json.loads((d / "meta.json").read_text())
    exp = d / "exports"
    exp.mkdir(exist_ok=True)
    clean = mt.load(d / "clean.ply")
    note = None

    if kind == "game":
        update(job_id, stage="Reducing triangles...", progress=20)
        m = mt.decimate(clean, opts.get("target_faces", 20000))
        if opts.get("texture"):
            update(job_id, stage="Painting a texture (UV unwrap + bake)...", progress=45)
            try:
                import torch
                code = torch.load(d / "scene_code.pt")
                m = mt.build_textured(engine.bake_texture(m, code, opts.get("tex_res", 1024)))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                note = f"Texture baking didn't work ({e}). Exported with vertex colors instead."
        update(job_id, stage="Writing GLB + OBJ...", progress=80)
        files, st = mt.export_game(m, exp, f"{meta['name']}_game", opts.get("height_m", 1.0))
    else:
        update(job_id, stage="Making it printable (watertight, flat base)...", progress=40)
        files, st = mt.export_print(clean, exp, f"{meta['name']}_print",
                                    opts.get("height_mm", 80.0), opts.get("flat_base", 3.0))
        if not st["watertight"]:
            note = "Heads up: this mesh still has holes. Most slicers will repair it, or try 'Remove floating bits'."

    update(job_id, progress=100, stage="Done!",
           result={"kind": kind, "files": [file_entry(model_id, f) for f in files],
                   "stats": st, "note": note, "model": summary(model_id)})


def worker():
    try:
        engine.load(progress=lambda m: status.update(message=m))
        status.update(state="ready", message="Ready", **engine.info())
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        status.update(state="error", message="The AI model failed to load.", error=str(e))
        return
    while True:
        job_id, fn, args = work_q.get()
        update(job_id, state="running")
        try:
            fn(job_id, *args)
            update(job_id, state="done")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            update(job_id, state="error", error=str(e) or type(e).__name__)


def new_job(fn, *args) -> str:
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {"id": job_id, "state": "queued", "stage": "Waiting in line...",
                        "progress": 0, "result": None, "error": None}
    work_q.put((job_id, fn, args))
    return job_id


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/m")
def mobile():
    return send_from_directory(WEB, "mobile.html")


@app.get("/vendor/<path:p>")
def vendor(p):
    return send_from_directory(WEB / "vendor", p)


@app.get("/files/<model_id>/<path:p>")
def files(model_id, p):
    d = safe_dir(model_id)
    as_dl = request.args.get("download") == "1"
    return send_from_directory(d, p, as_attachment=as_dl)


@app.get("/api/status")
def api_status():
    return jsonify({**status, "fake": FAKE, "queue": work_q.qsize(), "phone": phone.PHONE_ENABLED})


def _bool(v, default=False):
    if v is None:
        return default
    return str(v).lower() in ("1", "true", "yes", "on")


@app.post("/api/generate")
def api_generate():
    f = request.files.get("image")
    if not f:
        return jsonify(error="No picture was sent."), 400
    data = f.read()
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        return jsonify(error="That file isn't a picture I can read (try PNG, JPG or WEBP)."), 400
    form = request.form
    opts = {
        "remove_bg": _bool(form.get("remove_bg"), True),
        "fg_ratio": min(max(float(form.get("fg_ratio", 0.85)), 0.5), 1.0),
        "resolution": int(form.get("resolution", 256)) if int(form.get("resolution", 256)) in (128, 192, 256, 320) else 256,
        "smooth": min(max(int(form.get("smooth", 3)), 0), 30),
        "remove_floaters": _bool(form.get("remove_floaters"), True),
    }
    return jsonify(job_id=new_job(run_generate, data, f.filename or "picture", opts))


@app.post("/api/export")
def api_export():
    body = request.get_json(force=True, silent=True) or {}
    model_id = body.get("model_id", "")
    safe_dir(model_id)
    kind = body.get("kind")
    if kind not in ("game", "print"):
        return jsonify(error="Unknown export type."), 400
    o = body.get("options", {}) or {}
    opts = {
        "target_faces": min(max(int(o.get("target_faces", 20000)), 500), 500000),
        "texture": bool(o.get("texture", False)),
        "tex_res": int(o.get("tex_res", 1024)) if int(o.get("tex_res", 1024)) in (512, 1024, 2048) else 1024,
        "height_m": min(max(float(o.get("height_m", 1.0)), 0.01), 1000.0),
        "height_mm": min(max(float(o.get("height_mm", 80.0)), 5.0), 1000.0),
        "flat_base": min(max(float(o.get("flat_base", 3.0)), 0.0), 20.0),
    }
    return jsonify(job_id=new_job(run_export, model_id, kind, opts))


@app.get("/api/jobs/<job_id>")
def api_job(job_id):
    with jobs_lock:
        j = jobs.get(job_id)
        if not j:
            abort(404)
        return jsonify(j)


@app.get("/api/models")
def api_models():
    items = []
    for d in sorted(OUT.iterdir(), reverse=True):
        if (d / "meta.json").exists() and (d / "preview.glb").exists():
            try:
                items.append(summary(d.name))
            except Exception:
                pass
        if len(items) >= 40:
            break
    return jsonify(items)


@app.get("/api/models/<model_id>")
def api_model(model_id):
    safe_dir(model_id)
    return jsonify(summary(model_id))


@app.post("/api/open/<model_id>")
def api_open(model_id):
    d = safe_dir(model_id)
    target = d / "exports" if (d / "exports").is_dir() else d
    if sys.platform.startswith("win"):
        os.startfile(target)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return jsonify(ok=True)


# -------------------------------------------------------------------- main
def free_port(start: int = 7861) -> int:
    for port in range(start, start + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    port = free_port()
    app.config["PORT"] = port
    url = f"http://127.0.0.1:{port}"
    host = "0.0.0.0" if phone.PHONE_ENABLED else "127.0.0.1"
    print(f"\n  Shapeshot is running at {url}\n  (keep this window open; close it to quit)")
    if phone.PHONE_ENABLED:
        phone.get_key()
        print("  PHONE ACCESS ON - click 'Phone' in Shapeshot to pair your phone.")
        print("  If Windows asks, allow Python on PRIVATE networks.")
    print()
    if os.environ.get("SHAPESHOT_NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True, use_reloader=False)
