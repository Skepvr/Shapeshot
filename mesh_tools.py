"""
Mesh cleanup and exporters for Shapeshot.

Frames:
  raw   = whatever TripoSR outputs (Z-up-ish, used for texture baking)
  Y-up  = game engines / glTF / three.js / Blender import
  Z-up  = 3D-printing slicers (STL), sitting on the build plate at z = 0
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix

# Same rotations TripoSR's own demo uses to stand the model upright.
Y_UP_FROM_RAW = rotation_matrix(np.pi / 2, [0, 1, 0]) @ rotation_matrix(-np.pi / 2, [1, 0, 0])
Z_UP_FROM_Y_UP = rotation_matrix(np.pi / 2, [1, 0, 0])  # +Y -> +Z


def _has_vertex_colors(mesh: trimesh.Trimesh) -> bool:
    return getattr(mesh.visual, "kind", None) == "vertex"


def _export_glb(mesh: trimesh.Trimesh, path: Path) -> None:
    """glTF wants vertex colors in linear space; the AI gives sRGB (like the
    photo). Without this, colors look washed out in three.js / Blender."""
    if _has_vertex_colors(mesh):
        mesh = mesh.copy()
        c = np.asarray(mesh.visual.vertex_colors).astype(np.float64)
        rgb = c[:, :3] / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        c[:, :3] = np.round(lin * 255.0)
        mesh.visual.vertex_colors = c.astype(np.uint8)
    mesh.export(path, file_type="glb")


# ------------------------------------------------------------------ cleanup
def clean(mesh: trimesh.Trimesh, remove_floaters: bool = True, smooth: int = 0) -> trimesh.Trimesh:
    """Remove floating junk, close holes, make every triangle face outward,
    and optionally smooth the marching-cubes 'stair steps'."""
    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()

    if remove_floaters and len(mesh.faces):
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            biggest = max(len(p.faces) for p in parts)
            keep = [p for p in parts if len(p.faces) >= 0.10 * biggest]
            mesh = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]

    trimesh.repair.fill_holes(mesh)
    trimesh.repair.fix_normals(mesh)

    if smooth and smooth > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=int(smooth))
    return mesh


def decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Reduce triangle count (keeps the colors by copying from the closest
    original vertex)."""
    target_faces = int(target_faces)
    if target_faces <= 0 or len(mesh.faces) <= target_faces:
        return mesh.copy()
    import fast_simplification
    from scipy.spatial import cKDTree

    reduction = 1.0 - target_faces / len(mesh.faces)
    pts, tris = fast_simplification.simplify(
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int64),
        target_reduction=float(reduction),
    )
    out = trimesh.Trimesh(pts, tris, process=False)
    if _has_vertex_colors(mesh):
        _, idx = cKDTree(mesh.vertices).query(pts)
        out.visual.vertex_colors = np.asarray(mesh.visual.vertex_colors)[idx]
    out.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(out)
    return out


# ------------------------------------------------------------ positioning
def _ground_and_scale(mesh: trimesh.Trimesh, up_axis: int, height: float) -> trimesh.Trimesh:
    """Center on the other two axes, put the bottom at 0 and scale to height."""
    lo, hi = mesh.bounds
    size = hi[up_axis] - lo[up_axis]
    if size <= 0:
        return mesh
    s = height / size
    mesh.apply_scale(s)
    lo, hi = mesh.bounds
    shift = -(lo + hi) / 2.0
    shift[up_axis] = -lo[up_axis]
    mesh.apply_translation(shift)
    return mesh


def stats(mesh: trimesh.Trimesh, unit: str = "") -> dict:
    ext = mesh.extents if len(mesh.vertices) else np.zeros(3)
    d = {
        "triangles": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "watertight": bool(mesh.is_watertight),
        "size": [round(float(x), 2) for x in ext],
        "unit": unit,
    }
    if mesh.is_watertight and unit == "mm":
        d["volume_cm3"] = round(abs(float(mesh.volume)) / 1000.0, 1)
    return d


# ------------------------------------------------------------------ preview
def export_preview(clean_raw: trimesh.Trimesh, path: Path) -> dict:
    m = clean_raw.copy()
    m.apply_transform(Y_UP_FROM_RAW)
    _ground_and_scale(m, 1, 1.0)
    _export_glb(m, path)
    return stats(m)


# --------------------------------------------------------------------- game
def build_textured(baked: dict) -> trimesh.Trimesh:
    visual = trimesh.visual.TextureVisuals(uv=baked["uvs"], image=baked["image"])
    return trimesh.Trimesh(baked["vertices"], baked["faces"], visual=visual, process=False)


def export_game(mesh_raw: trimesh.Trimesh, out_dir: Path, name: str, height_m: float = 1.0) -> tuple[list[Path], dict]:
    """mesh_raw: cleaned (and optionally decimated / textured) raw-frame mesh.
    Writes <name>.glb and <name>_obj.zip (OBJ + MTL + texture)."""
    m = mesh_raw.copy()
    m.apply_transform(Y_UP_FROM_RAW)
    _ground_and_scale(m, 1, float(height_m))

    glb = out_dir / f"{name}.glb"
    _export_glb(m, glb)

    obj_text, extra = trimesh.exchange.obj.export_obj(
        m, include_normals=True, include_color=True, include_texture=True,
        return_texture=True, mtl_name=f"{name}.mtl",
    )
    zpath = out_dir / f"{name}_obj.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.obj", obj_text)
        for fname, data in (extra or {}).items():
            z.writestr(fname, data)
    return [glb, zpath], stats(m, "m")


# -------------------------------------------------------------------- print
def export_print(clean_raw: trimesh.Trimesh, out_dir: Path, name: str,
                 height_mm: float = 80.0, flat_base_pct: float = 3.0) -> tuple[list[Path], dict]:
    """Writes <name>.stl: Z-up, millimetres, sitting on the bed, optional flat base."""
    m = trimesh.Trimesh(clean_raw.vertices.copy(), clean_raw.faces.copy(), process=True)
    m.apply_transform(Y_UP_FROM_RAW)
    m.apply_transform(Z_UP_FROM_Y_UP)

    if flat_base_pct and flat_base_pct > 0:
        lo, hi = m.bounds
        zc = lo[2] + (hi[2] - lo[2]) * float(flat_base_pct) / 100.0
        try:
            cut = m.slice_plane(plane_origin=[0, 0, zc], plane_normal=[0, 0, 1], cap=True)
            if cut is not None and len(cut.faces):
                m = cut
        except Exception:
            pass  # keep the uncut model if capping fails

    m.merge_vertices()
    trimesh.repair.fill_holes(m)
    trimesh.repair.fix_normals(m)
    _ground_and_scale(m, 2, float(height_mm))

    stl = out_dir / f"{name}.stl"
    m.export(stl)
    return [stl], stats(m, "mm")


def load(path: Path) -> trimesh.Trimesh:
    return trimesh.load(path, process=False, force="mesh")


def to_bytes_glb(mesh: trimesh.Trimesh) -> bytes:
    buf = io.BytesIO()
    mesh.export(buf, file_type="glb")
    return buf.getvalue()


# ----------------------------------------------------------- multi-photo
def _axis_rotations() -> list[np.ndarray]:
    """All 24 ways to point a cube (every axis-aligned orientation)."""
    mats = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3):
            m = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                m[i, p] = s
            if np.linalg.det(m) > 0:  # rotations only, no mirror images
                mats.append(m)
    return mats


def _normalize(points: np.ndarray):
    lo, hi = points.min(0), points.max(0)
    center, size = (lo + hi) / 2, float((hi - lo).max()) or 1.0
    return center, size


def align_to_reference(target: trimesh.Trimesh, reference: trimesh.Trimesh,
                       samples: int = 2500, copy_colors: bool = True) -> tuple[trimesh.Trimesh, float]:
    """Move `target` (e.g. the multi-photo shape) into the position, size and
    facing of `reference` (the single-photo TripoSR model), then copy the
    reference's colors onto it. Tries all 24 orientations + ICP, keeps the best.
    Returns (aligned mesh, fit cost)."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    t_pts = trimesh.sample.sample_surface(target, samples, seed=1)[0]
    r_pts = trimesh.sample.sample_surface(reference, samples, seed=2)[0]
    tc, ts = _normalize(np.asarray(target.vertices))
    rc, rs = _normalize(np.asarray(reference.vertices))
    tn = (t_pts - tc) / ts
    rn = (r_pts - rc) / rs
    tree = cKDTree(rn)

    best = (np.inf, np.eye(4))
    for rot in _axis_rotations():
        init = np.eye(4)
        init[:3, :3] = rot
        try:
            m, _, cost = trimesh.registration.icp(tn, rn, initial=init, threshold=1e-5,
                                                  max_iterations=25, reflection=False,
                                                  translation=True, scale=True)
        except Exception:
            continue
        # symmetric fit: target->ref plus ref->target distance
        moved = trimesh.transform_points(tn, m)
        d1 = tree.query(moved)[0].mean()
        d2 = cKDTree(moved).query(rn)[0].mean()
        score = d1 + d2
        if score < best[0]:
            best = (score, m)
    del rng

    # full transform: un-normalize target -> best fit -> reference's real size/place
    to_norm = np.eye(4); to_norm[:3, :3] /= ts; to_norm[:3, 3] = -tc / ts
    from_norm = np.eye(4); from_norm[:3, :3] *= rs; from_norm[:3, 3] = rc
    full = from_norm @ best[1] @ to_norm

    out = trimesh.Trimesh(np.asarray(target.vertices).copy(), np.asarray(target.faces).copy(), process=False)
    out.apply_transform(full)
    if copy_colors and _has_vertex_colors(reference):
        _, idx = cKDTree(reference.vertices).query(out.vertices)
        out.visual.vertex_colors = np.asarray(reference.visual.vertex_colors)[idx]
    trimesh.repair.fix_normals(out)
    return out, float(best[0])


def raw_from_y_up(mesh_yup: trimesh.Trimesh) -> trimesh.Trimesh:
    """For a Y-up mesh with no reference: scale to ~TripoSR size and convert
    to the 'raw' frame the rest of the app expects."""
    m = mesh_yup.copy()
    c, s = _normalize(np.asarray(m.vertices))
    m.apply_translation(-c)
    m.apply_scale(1.0 / s)
    m.apply_transform(np.linalg.inv(Y_UP_FROM_RAW))
    return m
