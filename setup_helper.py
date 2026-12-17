"""Second half of setup.bat: fetches TripoSR's code + AI weights and checks the GPU."""
import io
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "huggingface"))
os.environ.setdefault("U2NET_HOME", str(ROOT / "models" / "rembg"))

TRIPOSR_ZIP = "https://github.com/VAST-AI-Research/TripoSR/archive/refs/heads/main.zip"


def step(msg):
    print(f"\n>> {msg}", flush=True)


def get_triposr_code():
    dest = ROOT / "triposr"
    if (dest / "tsr" / "system.py").exists():
        step("TripoSR code already downloaded.")
        return
    step("Downloading TripoSR code from GitHub...")
    data = urllib.request.urlopen(TRIPOSR_ZIP, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        top = z.namelist()[0].split("/")[0]
        if dest.exists():
            shutil.rmtree(dest)
        for member in z.namelist():
            rel = member[len(top) + 1:]
            if not rel or not (rel.startswith("tsr/") or rel == "LICENSE"):
                continue
            out = dest / rel
            if member.endswith("/"):
                out.mkdir(parents=True, exist_ok=True)
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(member))
    print("   saved to", dest)


def get_weights():
    from huggingface_hub import hf_hub_download

    step("Downloading the TripoSR AI model (about 1.7 GB, one time only)...")
    hf_hub_download("stabilityai/TripoSR", "config.yaml")
    hf_hub_download("stabilityai/TripoSR", "model.ckpt")
    hf_hub_download("facebook/dino-vitb16", "config.json")

    step("Downloading the background remover model...")
    import rembg
    try:
        rembg.new_session("isnet-general-use")
    except Exception:
        rembg.new_session()


HY_REPO_API = "https://api.github.com/repos/Tencent/Hunyuan3D-2/git/trees/main?recursive=1"
HY_RAW = "https://raw.githubusercontent.com/Tencent/Hunyuan3D-2/main/"
HY_ZIP = "https://github.com/Tencent/Hunyuan3D-2/archive/refs/heads/main.zip"


def _hy_wanted(path: str) -> bool:
    return path.startswith("hy3dgen/shapegen/") or path in (
        "hy3dgen/__init__.py", "hy3dgen/rembg.py", "LICENSE", "NOTICE")


def get_hunyuan_code():
    """Only the shape-generation part of Tencent's Hunyuan3D-2 (no compiling needed)."""
    import json
    dest = ROOT / "hunyuan"
    if (dest / "hy3dgen" / "shapegen" / "pipelines.py").exists():
        step("Multi-photo AI code already downloaded.")
        return
    step("Downloading the multi-photo AI code (Hunyuan3D-2mv) from GitHub...")
    try:
        tree = json.loads(urllib.request.urlopen(HY_REPO_API, timeout=60).read())["tree"]
        wanted = [t["path"] for t in tree if t["type"] == "blob" and _hy_wanted(t["path"])]
        for path in wanted:
            out = dest / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(urllib.request.urlopen(HY_RAW + path, timeout=120).read())
    except Exception as e:  # e.g. GitHub API limit: fall back to the full zip (~100 MB)
        print(f"   ({e}; downloading the whole repo zip instead)")
        data = urllib.request.urlopen(HY_ZIP, timeout=600).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            top = z.namelist()[0].split("/")[0]
            wanted = []
            for member in z.namelist():
                rel = member[len(top) + 1:]
                if rel and not member.endswith("/") and _hy_wanted(rel):
                    out = dest / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(member))
                    wanted.append(rel)
    print(f"   {len(wanted)} files saved to", dest)


def get_hunyuan_weights():
    from huggingface_hub import snapshot_download

    step("Downloading the multi-photo AI model (about 5 GB, one time only)...")
    local = ROOT / "models" / "hy3dgen" / "tencent" / "Hunyuan3D-2mv"
    snapshot_download(
        "tencent/Hunyuan3D-2mv",
        local_dir=str(local),
        allow_patterns=["hunyuan3d-dit-v2-mv-turbo/config.yaml",
                        "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors"],
    )


def check_gpu():
    step("Checking your graphics card...")
    import torch
    print("   PyTorch", torch.__version__)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"   GPU found: {p.name} ({p.total_memory / 1024**3:.1f} GB) - fast mode!")
    else:
        print("   WARNING: no CUDA GPU found, Shapeshot will run on the CPU (several minutes per model).")
        print("   Fix: update your NVIDIA driver (GeForce Experience / nvidia.com), then run setup.bat again.")


def check_engine_imports():
    step("Testing the engine...")
    sys.path.insert(0, str(ROOT))
    from engine import TRIPOSR_DIR, _install_marching_cubes_shim
    sys.path.insert(0, str(TRIPOSR_DIR))
    _install_marching_cubes_shim()
    import tsr.system  # noqa: F401
    print("   TripoSR imports OK (no torchmcubes compile needed).")


if __name__ == "__main__":
    get_triposr_code()
    check_engine_imports()
    get_weights()
    try:
        get_hunyuan_code()
        get_hunyuan_weights()
    except Exception as e:  # multi-photo is optional: don't fail the whole setup
        print(f"\n   WARNING: multi-photo mode couldn't be installed ({e}).")
        print("   Single-photo mode still works. Run setup.bat again later to retry.")
    check_gpu()
    print("\nAll set! Double-click start.bat to open Shapeshot.")
