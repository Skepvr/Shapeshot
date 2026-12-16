"""
Shapeshot AI engine: wraps TripoSR (single image -> 3D mesh).

- Uses scikit-image for marching cubes, so the hard-to-compile `torchmcubes`
  package is NOT needed on Windows.
- Falls back to smaller memory chunks, then to the CPU, if the GPU runs out
  of video memory (handy on 6 GB cards like the GTX 1660 Super).
"""
from __future__ import annotations

import gc
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
TRIPOSR_DIR = ROOT / "triposr"


# --------------------------------------------------------------------------
# torchmcubes replacement (pure pip install, no C++/CUDA compiler needed)
# --------------------------------------------------------------------------
def _install_marching_cubes_shim() -> None:
    try:
        import torchmcubes  # noqa: F401  (a real build is fine too)
        return
    except Exception:
        pass

    import torch
    from skimage.measure import marching_cubes as sk_marching_cubes

    def marching_cubes(vol, thresh):
        arr = vol.detach().float().cpu().numpy()
        try:
            # TripoSR passes "density - threshold", so positive = inside.
            # 'ascent' gives outward-facing triangles for that convention.
            verts, faces, _, _ = sk_marching_cubes(
                arr, level=float(thresh), gradient_direction="ascent"
            )
        except (ValueError, RuntimeError):
            raise RuntimeError(
                "The AI couldn't find a solid object in this picture. Try a "
                "photo with one clear subject, or turn 'Remove background' on."
            )
        # torchmcubes returns (x, y, z) = reversed array-axis order; TripoSR
        # flips it back with [2, 1, 0], so we hand it the same layout.
        verts = np.ascontiguousarray(verts[:, ::-1], dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int64)
        return torch.from_numpy(verts), torch.from_numpy(faces)

    shim = types.ModuleType("torchmcubes")
    shim.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = shim


def _is_oom(err: BaseException) -> bool:
    return "out of memory" in str(err).lower() or type(err).__name__ == "OutOfMemoryError"


class TripoEngine:
    name = "TripoSR"

    def __init__(self):
        self.model = None
        self.device = "cpu"
        self.rembg_session = None
        self.chunk_size = 8192
        self.gpu_name = None
        self.vram_gb = None

    # ---------------------------------------------------------------- load
    def load(self, progress=lambda msg: None):
        if not (TRIPOSR_DIR / "tsr").is_dir():
            raise RuntimeError(
                "TripoSR code is missing. Run setup.bat again (it downloads it into the 'triposr' folder)."
            )
        if str(TRIPOSR_DIR) not in sys.path:
            sys.path.insert(0, str(TRIPOSR_DIR))
        _install_marching_cubes_shim()

        import torch
        from tsr.system import TSR

        if torch.cuda.is_available():
            self.device = "cuda:0"
            props = torch.cuda.get_device_properties(0)
            self.gpu_name = props.name
            self.vram_gb = round(props.total_memory / 1024**3, 1)
            # 6 GB cards: start with a smaller chunk so we rarely hit OOM.
            self.chunk_size = 8192 if self.vram_gb >= 10 else 4096
        else:
            self.device = "cpu"

        progress("Loading TripoSR (the first run downloads about 1.7 GB)...")
        try:
            model = TSR.from_pretrained(
                "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
            )
        except Exception as e:  # newer PyTorch's stricter torch.load default
            if "weights_only" not in str(e):
                raise
            import os
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # official Stability AI file
            model = TSR.from_pretrained(
                "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
            )
        model.renderer.set_chunk_size(self.chunk_size)
        model.to(self.device)
        model.eval()
        self.model = model

        progress("Loading background remover...")
        import rembg

        try:
            self.rembg_session = rembg.new_session("isnet-general-use")
        except Exception:
            self.rembg_session = rembg.new_session()

    # ---------------------------------------------------------- preprocess
    def preprocess(self, image: Image.Image, remove_bg: bool, fg_ratio: float):
        """Returns (cutout RGBA for display, gray-composited RGB for the model)."""
        from tsr.utils import remove_background, resize_foreground

        image.thumbnail((1024, 1024))
        has_alpha = image.mode in ("RGBA", "LA") or "transparency" in image.info
        image = image.convert("RGBA") if has_alpha else image.convert("RGB")

        if remove_bg:
            # (a PNG that already has a transparent background is kept as-is)
            cut = remove_background(image, self.rembg_session)
            cut = resize_foreground(cut.convert("RGBA"), fg_ratio)
        elif has_alpha and np.array(image)[:, :, 3].min() < 255:
            cut = resize_foreground(image, fg_ratio)
        else:
            # No background removal: just pad the photo to a square.
            rgba = image.convert("RGBA")
            side = max(rgba.size)
            cut = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            cut.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))

        arr = np.asarray(cut).astype(np.float32) / 255.0
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        model_in = Image.fromarray((rgb * 255.0).astype(np.uint8))
        return cut, model_in

    # ------------------------------------------------------------ generate
    def generate(self, model_in: Image.Image, resolution: int, progress=lambda msg: None):
        """Returns (raw trimesh with vertex colors, scene_code tensor on CPU)."""
        import torch

        chunk_sizes = [c for c in (self.chunk_size, 2048, 512) if c <= self.chunk_size]
        last_err = None
        for chunk in chunk_sizes:
            try:
                self.model.renderer.set_chunk_size(chunk)
                return self._run(model_in, resolution, progress)
            except Exception as e:  # noqa: BLE001
                if not (_is_oom(e) and self.device.startswith("cuda")):
                    raise
                last_err = e
                progress(f"GPU memory full, retrying with smaller chunks ({chunk} -> less)...")
                gc.collect()
                torch.cuda.empty_cache()

        # Last resort: run this one job on the CPU (slow but works).
        progress("GPU out of memory - running this one on the CPU (slower)...")
        gpu = self.device
        try:
            self.model.to("cpu")
            torch.cuda.empty_cache()
            self.device = "cpu"
            self.model.renderer.set_chunk_size(8192)
            return self._run(model_in, resolution, progress)
        except Exception:
            raise RuntimeError(f"Ran out of memory even on the CPU: {last_err}")
        finally:
            self.device = gpu
            self.model.to(gpu)
            self.model.renderer.set_chunk_size(self.chunk_size)

    def _run(self, model_in, resolution, progress):
        import torch

        with torch.no_grad():
            progress("AI is imagining the 3D shape...")
            scene_codes = self.model([model_in], device=self.device)
            progress("Carving the mesh (marching cubes)...")
            meshes = self.model.extract_mesh(scene_codes, True, resolution=int(resolution))
        mesh = meshes[0]
        code = scene_codes[0].detach().cpu()
        del scene_codes
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return mesh, code

    # ---------------------------------------------------------------- bake
    def bake_texture(self, mesh_raw, scene_code, tex_res: int = 1024):
        """UV-unwraps the (raw-frame) mesh and paints a texture from the AI.
        Returns dict with vertices, faces, uvs, image (PIL)."""
        import torch
        from tsr.bake_texture import bake_texture

        with torch.no_grad():
            out = bake_texture(mesh_raw, self.model, scene_code.to(self.device), int(tex_res))
        colors = np.clip(np.asarray(out["colors"]) * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(colors).transpose(Image.FLIP_TOP_BOTTOM)
        vm = np.asarray(out["vmapping"]).astype(np.int64)
        return {
            "vertices": np.asarray(mesh_raw.vertices)[vm],
            "faces": np.asarray(out["indices"]).reshape(-1, 3).astype(np.int64),
            "uvs": np.asarray(out["uvs"]),
            "image": img.convert("RGBA"),
        }

    def info(self):
        return {"device": "GPU" if self.device.startswith("cuda") else "CPU",
                "gpu_name": self.gpu_name, "vram_gb": self.vram_gb, "engine": self.name}


# --------------------------------------------------------------------------
# Stand-in engine for testing the app without the AI (set SHAPESHOT_FAKE=1)
# --------------------------------------------------------------------------
class FakeEngine(TripoEngine):
    name = "Test engine (no AI)"

    def load(self, progress=lambda m: None):
        progress("Loading test engine...")

    def preprocess(self, image, remove_bg, fg_ratio):
        image = image.convert("RGBA")
        side = max(image.size)
        sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        sq.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        arr = np.asarray(sq).astype(np.float32) / 255.0
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        return sq, Image.fromarray((rgb * 255).astype(np.uint8))

    def generate(self, model_in, resolution, progress=lambda m: None):
        import trimesh
        from scipy.ndimage import distance_transform_edt
        from skimage.measure import marching_cubes

        progress("Building a stand-in shape from the picture...")
        n = int(min(resolution, 160))
        img = np.asarray(model_in.convert("RGB").resize((n, n))).astype(np.float32) / 255
        sil = np.abs(img - 0.5).sum(axis=2) > 0.08            # not-gray = object
        if sil.sum() < 20:
            sil[n // 4: 3 * n // 4, n // 4: 3 * n // 4] = True
        d = distance_transform_edt(sil) / n                     # puffy thickness
        z = np.linspace(-0.5, 0.5, n)
        vol = d[:, :, None] * 0.8 - np.abs(z)[None, None, :]    # (row, col, depth)
        v, f, _, _ = marching_cubes(vol, 0.0, gradient_direction="ascent")
        rows, cols = v[:, 0].astype(int).clip(0, n - 1), v[:, 1].astype(int).clip(0, n - 1)
        colors = (img[rows, cols] * 255).astype(np.uint8)
        # Y-up frame: x = col, y = -row, z = depth
        pts = np.stack([v[:, 1], -v[:, 0], v[:, 2]], axis=1) / n
        mesh = trimesh.Trimesh(pts, f, vertex_colors=colors, process=False)
        from mesh_tools import Y_UP_FROM_RAW
        mesh.apply_transform(np.linalg.inv(Y_UP_FROM_RAW))       # into "raw" frame
        return mesh, None

    def bake_texture(self, mesh_raw, scene_code, tex_res=1024):
        raise RuntimeError("Texture baking needs the real AI engine.")

    def info(self):
        return {"device": "CPU", "gpu_name": None, "vram_gb": None, "engine": self.name}
