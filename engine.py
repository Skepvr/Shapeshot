"""
Shapeshot AI engine: wraps TripoSR (single image -> 3D mesh).

- Uses scikit-image for marching cubes, so the hard-to-compile `torchmcubes`
  package is NOT needed on Windows.
- Falls back to smaller memory chunks, then to the CPU, if the GPU runs out
  of video memory (handy on 6 GB cards like the GTX 1660 Super).
"""
from __future__ import annotations

import gc
import traceback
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

    def park(self):
        """Move TripoSR off the GPU so the multi-photo AI has room."""
        if self.model is not None and self.device.startswith("cuda"):
            import torch
            self.model.to("cpu")
            torch.cuda.empty_cache()

    def unpark(self):
        if self.model is not None and self.device.startswith("cuda"):
            self.model.to(self.device)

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


# --------------------------------------------------------------------------
# Multi-photo engine: Hunyuan3D-2mv (front / left / back / right photos)
# --------------------------------------------------------------------------
HUNYUAN_DIR = ROOT / "hunyuan"
HY_REPO = "tencent/Hunyuan3D-2mv"
HY_SUBFOLDER = "hunyuan3d-dit-v2-mv-turbo"   # 5-step "turbo" version
HY_MODELS = ROOT / "models" / "hy3dgen"


class HunyuanMVEngine:
    """Shape from 1-4 labelled photos. Shape only (colors come from TripoSR).

    6 GB cards: the model is ~5 GB, so it runs with CPU offload (each part
    goes to the GPU only while it's working). Falls back to full precision on
    the CPU if the GPU result comes out empty (some GTX 16xx cards misbehave
    in half precision)."""

    name = "Hunyuan3D-2mv"

    def __init__(self):
        self.pipe = None
        self.cuda = False

    def available(self) -> bool:
        return (HUNYUAN_DIR / "hy3dgen" / "shapegen").is_dir()

    def load(self, progress=lambda m: None):
        if not self.available():
            raise RuntimeError(
                "The multi-photo AI isn't installed yet. Run setup.bat again "
                "(it downloads it, about 5 GB), then restart Shapeshot."
            )
        if str(HUNYUAN_DIR) not in sys.path:
            sys.path.insert(0, str(HUNYUAN_DIR))
        import os
        os.environ.setdefault("HY3DGEN_MODELS", str(HY_MODELS))
        import torch
        self.cuda = torch.cuda.is_available()
        progress("Loading the multi-photo AI (Hunyuan3D-2mv)...")
        self._build(torch.float16 if self.cuda else torch.float32, gpu=self.cuda)

    def _files(self):
        """Find the downloaded config + weights (setup.bat puts them here)."""
        folder = HY_MODELS / HY_REPO / HY_SUBFOLDER
        if not (folder / "model.fp16.safetensors").exists():
            from huggingface_hub import snapshot_download
            snapshot_download(HY_REPO, local_dir=str(HY_MODELS / HY_REPO), allow_patterns=[
                f"{HY_SUBFOLDER}/config.yaml", f"{HY_SUBFOLDER}/model.fp16.safetensors"])
        return folder / "config.yaml", folder / "model.fp16.safetensors"

    def _build(self, dtype, gpu: bool):
        """Memory-light loading. Hunyuan's own loader first builds the whole
        model in full precision (~10 GB of RAM) and then copies the weights in,
        which runs a 16 GB PC out of memory. Here the model is built as an
        empty shell and the file's half-precision weights are dropped straight
        in, so loading needs about the size of the file (~5 GB)."""
        import safetensors.torch
        import torch
        import yaml
        from accelerate import init_empty_weights
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        from hy3dgen.shapegen.pipelines import instantiate_from_config

        self.pipe = None
        gc.collect()
        config_path, ckpt_path = self._files()
        cfg = yaml.safe_load(open(config_path))
        flat = safetensors.torch.load_file(str(ckpt_path), device="cpu")
        parts: dict = {}
        for key in list(flat.keys()):
            part, rest = key.split(".", 1)
            parts.setdefault(part, {})[rest] = flat.pop(key)
        del flat

        def build(name, strict=True):
            with init_empty_weights(include_buffers=False):
                module = instantiate_from_config(cfg[name])
            if name in parts:
                module.load_state_dict(parts.pop(name), strict=strict, assign=True)
            # anything the file didn't include (unused parts) gets real, empty memory
            for mod in module.modules():
                for pname, p in list(mod.named_parameters(recurse=False)):
                    if p.is_meta:
                        setattr(mod, pname, torch.nn.Parameter(torch.zeros(p.shape, dtype=dtype), requires_grad=False))
            return module.to(dtype=dtype).eval().requires_grad_(False)

        model = build("model")
        vae = build("vae", strict=False)
        conditioner = build("conditioner")
        parts.clear()
        gc.collect()
        pipe = Hunyuan3DDiTFlowMatchingPipeline(
            vae=vae, model=model, conditioner=conditioner,
            scheduler=instantiate_from_config(cfg["scheduler"]),
            image_processor=instantiate_from_config(cfg["image_processor"]),
            device="cpu", dtype=dtype,
        )
        self._last_hook = None
        if gpu:
            self._attach_offload(pipe, torch.device("cuda:0"))
        self.pipe = pipe
        self.dtype = dtype
        self.on_gpu = gpu

    def _attach_offload(self, pipe, device):
        """Keep the weights in normal memory and move each part (image reader ->
        shape model -> mesh decoder) onto the GPU only while it runs; the part
        before it moves back off first. Hunyuan's own enable_model_cpu_offload()
        is broken (it uses an attribute the pipeline doesn't have)."""
        from accelerate import cpu_offload_with_hook

        hook = None
        for part in (pipe.conditioner, pipe.model, pipe.vae):
            _, hook = cpu_offload_with_hook(part, device, prev_module_hook=hook)
        self._last_hook = hook
        # the pipeline makes its working tensors on pipe.device
        pipe.device = device

    def _free_gpu(self):
        """Move the last part (mesh decoder) off the GPU so TripoSR fits again."""
        hook = getattr(self, "_last_hook", None)
        if hook is not None:
            hook.offload()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(self, views: dict, resolution: int, progress=lambda m: None):
        """views: {'front': RGBA PIL, 'left': ..., 'back': ..., 'right': ...}"""
        import torch

        def run():
            mesh = self.pipe(
                image=views,
                num_inference_steps=5,
                octree_resolution=int(resolution),
                num_chunks=8000,
                generator=torch.manual_seed(1234),
                output_type="trimesh",
                enable_pbar=False,
            )[0]
            if mesh is None or len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
                raise ValueError("empty result")
            return mesh

        progress(f"Multi-photo AI is building the shape from {len(views)} photos...")
        try:
            with torch.no_grad():
                return run()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if "out of memory" in str(e).lower():
                raise RuntimeError(
                    "Ran out of memory. Close other big programs (games, Chrome tabs), "
                    "or use a lower Detail setting, then try again."
                )
            raise RuntimeError(
                f"The multi-photo AI couldn't build a shape ({e}). "
                "Try clearer photos with plain backgrounds, or use just the front photo."
            )
        finally:
            self._free_gpu()

    def to_cpu(self):
        pass  # with CPU offload it already gives the GPU back after each run


class FakeMVEngine(HunyuanMVEngine):
    """Test stand-in: makes the front stand-in shape, turned and scaled oddly,
    so the alignment step gets exercised."""
    name = "Test multi-photo engine (no AI)"

    def available(self):
        return True

    def load(self, progress=lambda m: None):
        progress("Loading test multi-photo engine...")

    def generate(self, views, resolution, progress=lambda m: None):
        import trimesh
        progress(f"Building a stand-in shape from {len(views)} photos...")
        fe = FakeEngine()
        front = views["front"]
        arr = np.asarray(front.convert("RGBA")).astype(np.float32) / 255
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        mesh, _ = fe.generate(Image.fromarray((rgb * 255).astype(np.uint8)), 192)
        m = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)   # shape only
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        m.apply_scale(2.3)
        return m
