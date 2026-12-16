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
    check_gpu()
    print("\nAll set! Double-click start.bat to open Shapeshot.")
