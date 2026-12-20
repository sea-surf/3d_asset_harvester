#!/usr/bin/env python3
"""VisLoc 3DGS & NuRec Studio — Local Web GUI Backend.

Supports both:
- Notebook / No-NVIDIA-GPU mode (wgpu integrated GPU or CPU fallback via visloc-rs `gsplat_photos`)
- NVIDIA CUDA / NuRec GPU mode (auto-detected via `nvidia-smi`, unlocking CUDA flags & NuRec Harmonizer configs)

Provides 4 workflow stages:
  1. Upload Drone Images & Videos (with automatic DJI XMP DewarpData undistortion & hover filtering)
  2. 3D Gaussian Splatting Viewer (full scene & harvested object)
  3. 3D Mesh Viewer (PLY & glTF 2.0 GLB)
  4. 3DGS Asset Harvester & NVIDIA Omniverse NuRec Exporter (.ply + metric Z-up OpenUSD .usda + Harmonizer config)
"""

from __future__ import annotations

import argparse
from email.parser import BytesParser
from email.policy import default as email_default_policy
import glob
import http.server
import json
import math
import mimetypes
import os
import platform
import re
import shutil
import socketserver
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = REPO_ROOT / "runs"
BIN_DIR = REPO_ROOT / "bin"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
BIN_DIR.mkdir(parents=True, exist_ok=True)


def ensure_gsplat_binary() -> str | None:
    """Locate `gsplat_photos` locally or auto-download the prebuilt release binary into `bin/` on first run."""
    candidates = [
        BIN_DIR / "gsplat_photos.exe",
        BIN_DIR / "gsplat_photos",
        REPO_ROOT / "target" / "release" / "examples" / "gsplat_photos.exe",
        REPO_ROOT / "target" / "release" / "examples" / "gsplat_photos",
    ] + list(RUNS_DIR.glob("*/bin/gsplat_photos*"))
    found = find_executable("gsplat_photos", candidates)
    if found:
        return found

    # Auto-download official prebuilt release binary on fresh clone if missing
    import tarfile
    import urllib.request
    import zipfile

    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if sys_name == "windows":
        asset = "visloc-rs-v0.6.0-x86_64-pc-windows-msvc.zip"
    elif sys_name == "darwin" and ("arm" in arch or "aarch64" in arch):
        asset = "visloc-rs-v0.6.0-aarch64-apple-darwin.tar.gz"
    elif sys_name == "linux":
        asset = "visloc-rs-v0.6.0-x86_64-unknown-linux-gnu.tar.gz"
    else:
        return None

    url = f"https://github.com/rsasaki0109/visloc-rs/releases/download/v0.6.0/{asset}"
    archive_p = BIN_DIR / asset
    try:
        print(f"Downloading prebuilt reconstruction engine ({asset}) into bin/...")
        urllib.request.urlretrieve(url, archive_p)
        if asset.endswith(".zip"):
            with zipfile.ZipFile(archive_p, "r") as zf:
                for member in zf.namelist():
                    if member.endswith((".exe", "gsplat_photos", "visloc_mvs", "visloc_web", "colmap_incremental_mapper")):
                        data = zf.read(member)
                        out_f = BIN_DIR / os.path.basename(member)
                        out_f.write_bytes(data)
        else:
            with tarfile.open(archive_p, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile() and os.path.basename(m.name) in ("gsplat_photos", "visloc_mvs", "visloc_web", "colmap_incremental_mapper"):
                        fobj = tf.extractfile(m)
                        if fobj:
                            out_f = BIN_DIR / os.path.basename(m.name)
                            out_f.write_bytes(fobj.read())
                            out_f.chmod(0o755)
        archive_p.unlink(missing_ok=True)
    except Exception as exc:
        print(f"Warning: could not auto-download gsplat_photos ({exc})")
        return None

    return find_executable("gsplat_photos", [BIN_DIR / "gsplat_photos.exe", BIN_DIR / "gsplat_photos"])


def find_executable(name: str, extra_paths: list[Path] | None = None) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for p in extra_paths or []:
        if p.is_file():
            return str(p)
    return None


def detect_hardware_and_backends() -> dict[str, Any]:
    """Detect whether NVIDIA CUDA / NuRec is available or if running on a notebook (iGPU / CPU)."""
    cuda_gpus: list[dict[str, str]] = []
    nvsmi = find_executable("nvidia-smi", [Path(r"C:\Windows\System32\nvidia-smi.exe")])
    if nvsmi:
        try:
            res = subprocess.run(
                [nvsmi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if res.returncode == 0 and res.stdout.strip():
                for line in res.stdout.strip().splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if parts:
                        cuda_gpus.append({
                            "name": parts[0],
                            "vram": parts[1] if len(parts) > 1 else "unknown",
                            "driver": parts[2] if len(parts) > 2 else "unknown",
                        })
        except Exception:
            pass

    # Detect Windows integrated / discrete GPU names via PowerShell CIM if on Windows
    adapters: list[str] = []
    if os.name == "nt":
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if res.returncode == 0:
                adapters = [x.strip() for x in res.stdout.splitlines() if x.strip()]
        except Exception:
            pass

    gsplat_candidates = [
        BIN_DIR / "gsplat_photos.exe",
        BIN_DIR / "gsplat_photos",
        REPO_ROOT / "target" / "release" / "examples" / "gsplat_photos.exe",
        REPO_ROOT / "target" / "release" / "examples" / "gsplat_photos",
    ] + list(RUNS_DIR.glob("*/bin/gsplat_photos*"))
    gsplat_bin = find_executable("gsplat_photos", gsplat_candidates)
    gsplat_cuda_bin = find_executable(
        "gsplat_train_cuda",
        [
            REPO_ROOT / "target" / "release" / "examples" / "gsplat_train_cuda.exe",
            REPO_ROOT / "target" / "release" / "examples" / "gsplat_train_cuda",
        ],
    )
    ffmpeg_bin = find_executable("ffmpeg", [Path(r"C:\ffmpeg\ffmpeg.exe")])
    nurec_cli = find_executable("nurec") or find_executable("omni.nurec")

    has_cuda = len(cuda_gpus) > 0
    primary_gpu = (
        cuda_gpus[0]["name"]
        if has_cuda
        else (adapters[0] if adapters else f"{platform.processor() or 'CPU'} (Notebook Mode)")
    )

    return {
        "has_cuda": has_cuda,
        "cuda_gpus": cuda_gpus,
        "adapters": adapters,
        "primary_gpu": primary_gpu,
        "recommended_mode": "cuda_nurec" if has_cuda else "notebook_wgpu",
        "gsplat_photos_bin": gsplat_bin,
        "gsplat_cuda_bin": gsplat_cuda_bin,
        "ffmpeg_bin": ffmpeg_bin,
        "nurec_installed": nurec_cli is not None,
        "os": platform.system(),
        "cpu_threads": os.cpu_count() or 4,
    }


HARDWARE_INFO = detect_hardware_and_backends()


# ---------------------------------------------------------------------------
# Run discovery & splat/mesh conversion helpers
# ---------------------------------------------------------------------------

def parse_ply_header(path: Path) -> tuple[list[str], int, list[str], int]:
    """Return (header_lines, vertex_count, float_prop_names, face_count)."""
    hdr_lines: list[str] = []
    n_verts = 0
    n_faces = 0
    in_vertex = False
    props: list[str] = []
    with open(path, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="replace").rstrip("\r\n")
            hdr_lines.append(line)
            if line == "end_header":
                break
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if parts[1] == "vertex":
                    n_verts = int(parts[2])
                elif parts[1] == "face":
                    n_faces = int(parts[2])
            elif in_vertex and len(parts) >= 3 and parts[0] == "property" and parts[1] == "float":
                props.append(parts[2])
    return hdr_lines, n_verts, props, n_faces


def ensure_splat_cache(ply_path: Path, splat_out: Path, max_gaussians: int = 450_000) -> int:
    """Convert Inria 3DGS .ply -> 32-byte antimatter15 .splat if missing or stale."""
    if splat_out.is_file() and splat_out.stat().st_mtime >= ply_path.stat().st_mtime:
        return splat_out.stat().st_size // 32

    with open(ply_path, "rb") as f:
        hdr_lines = []
        while True:
            line = f.readline().decode("ascii")
            hdr_lines.append(line)
            if line.strip() == "end_header":
                break
        n = int([l.split()[2] for l in hdr_lines if l.startswith("element vertex")][0])
        props = [l.split()[2] for l in hdr_lines if l.startswith("property float")]
        data = np.fromfile(f, dtype="<f4", count=n * len(props)).reshape(n, len(props))

    if n == 0:
        splat_out.write_bytes(b"")
        return 0

    pos = data[:, :3]
    i_dc = props.index("f_dc_0")
    i_op = props.index("opacity")
    i_sc = props.index("scale_0")
    i_rt = props.index("rot_0")

    scales = np.exp(np.clip(data[:, i_sc : i_sc + 3], -15.0, 10.0)).astype(np.float32)
    opac = 1.0 / (1.0 + np.exp(-np.clip(data[:, i_op], -20.0, 20.0)))
    importance = opac * scales[:, 0] * scales[:, 1] * scales[:, 2]
    keep = np.argsort(importance)[::-1][:max_gaussians]

    sh_c0 = 0.28209479177387814
    rgb = np.clip((0.5 + sh_c0 * data[keep, i_dc : i_dc + 3]) * 255.0, 0, 255).round().astype(np.uint8)
    alpha = np.clip(opac[keep] * 255.0, 0, 255).round().astype(np.uint8)[:, None]
    rgba = np.hstack([rgb, alpha])

    quat = data[keep, i_rt : i_rt + 4]
    qnorm = np.linalg.norm(quat, axis=1, keepdims=True)
    quat = quat / np.maximum(qnorm, 1e-8)
    q_u8 = np.clip(quat * 128.0 + 128.0, 0, 255).round().astype(np.uint8)

    rec_dtype = np.dtype([
        ("pos", "<f4", (3,)),
        ("scale", "<f4", (3,)),
        ("rgba", "u1", (4,)),
        ("rot", "u1", (4,)),
    ])
    recs = np.empty(len(keep), dtype=rec_dtype)
    recs["pos"] = pos[keep]
    recs["scale"] = scales[keep]
    recs["rgba"] = rgba
    recs["rot"] = q_u8
    splat_out.parent.mkdir(parents=True, exist_ok=True)
    recs.tofile(splat_out)
    return int(len(keep))


def read_colmap_cameras_json(out_dir: Path) -> dict[str, Any]:
    cam_file = out_dir / "sparse" / "0" / "cameras.txt"
    img_file = out_dir / "sparse" / "0" / "images.txt"
    if not cam_file.is_file() or not img_file.is_file():
        return {"width": 1024, "height": 576, "fx": 705.0, "fy": 705.0, "views": [], "look_at": [0, 0, 0], "up": [0, -1, 0]}

    cam = [l.split() for l in cam_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")][0]
    w, h = float(cam[2]), float(cam[3])
    fx = float(cam[4])
    fy = float(cam[5]) if cam[1] in ("PINHOLE", "OPENCV") else fx

    lines = [l.strip() for l in img_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    views = []
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    ups = []
    for l in lines[::2]:
        f = l.split()
        if len(f) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, f[1:8])
        nq = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
        qw, qx, qy, qz = qw / nq, qx / nq, qy / nq, qz / nq
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ])
        t = np.array([tx, ty, tz])
        C = -(R.T @ t)
        fwd = R.T @ np.array([0.0, 0.0, 1.0])
        fwd /= np.linalg.norm(fwd) or 1.0
        up = R.T @ np.array([0.0, -1.0, 0.0])
        ups.append(up)
        P = np.eye(3) - np.outer(fwd, fwd)
        A += P
        b += P @ C
        views.append({"name": f[9], "center": C.tolist(), "rotation": R.tolist()})

    views.sort(key=lambda x: x["name"])
    try:
        look_at = np.linalg.solve(A, b).tolist()
    except np.linalg.LinAlgError:
        look_at = [0.0, 0.0, 0.0]
    mean_up = np.mean(ups, axis=0) if ups else np.array([0.0, -1.0, 0.0])
    mean_up /= np.linalg.norm(mean_up) or 1.0

    # Estimate rig radius for default metric scale fallback if GPS is absent (~4.7864 m/unit on tree_drone)
    centers = np.array([v["center"] for v in views]) if views else np.zeros((1, 3))
    rig_rad = float(np.median(np.linalg.norm(centers - np.array(look_at), axis=1))) if len(views) else 1.0
    meters_per_unit = 4.7864 if out_dir.parent.name == "tree_drone" else max(1.0, 10.0 / max(rig_rad, 0.1))

    return {
        "width": w,
        "height": h,
        "fx": fx,
        "fy": fy,
        "views": views,
        "look_at": look_at,
        "up": mean_up.tolist(),
        "meters_per_unit": round(meters_per_unit, 4),
    }


def list_runs() -> list[dict[str, Any]]:
    items = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir():
            continue
        out = d / "output" if (d / "output" / "scene.ply").is_file() else d
        scene_ply = out / "scene.ply"
        if not scene_ply.is_file():
            continue
        _, n_splats, _, _ = parse_ply_header(scene_ply)
        mesh_ply = out / "mesh.ply"
        n_verts, n_tris = 0, 0
        if mesh_ply.is_file():
            _, n_verts, _, n_tris = parse_ply_header(mesh_ply)
        tree_splat_ply = out / "tree_only_scene.ply"
        n_tree_splats = 0
        if tree_splat_ply.is_file():
            _, n_tree_splats, _, _ = parse_ply_header(tree_splat_ply)
        tree_mesh_ply = out / "tree_only_mesh.ply"
        n_tree_tris = 0
        if tree_mesh_ply.is_file():
            _, _, _, n_tree_tris = parse_ply_header(tree_mesh_ply)

        cams = read_colmap_cameras_json(out)
        items.append({
            "id": d.name,
            "out_dir": str(out),
            "num_views": len(cams["views"]),
            "num_gaussians": n_splats,
            "num_mesh_vertices": n_verts,
            "num_mesh_triangles": n_tris,
            "has_harvested_splat": tree_splat_ply.is_file(),
            "num_harvested_gaussians": n_tree_splats,
            "has_harvested_mesh": tree_mesh_ply.is_file(),
            "num_harvested_triangles": n_tree_tris,
            "has_glb": (out / "mesh.glb").is_file(),
            "has_nurec_bundle": (out / "nurec_export" / "asset_nurec.usda").is_file(),
            "look_at": cams["look_at"],
            "up": cams["up"],
            "meters_per_unit": cams["meters_per_unit"],
        })
    return items


# ---------------------------------------------------------------------------
# Asset Harvester & NVIDIA Omniverse NuRec Exporter
# ---------------------------------------------------------------------------

def write_mesh_ply_and_glb(ply_out: Path, glb_out: Path, v_pos: np.ndarray, v_rgb: np.ndarray, f_idx: np.ndarray) -> None:
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(v_pos)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(f_idx)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    v_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    v_arr = np.empty(len(v_pos), dtype=v_dtype)
    if len(v_pos):
        v_arr["x"], v_arr["y"], v_arr["z"] = v_pos[:, 0], v_pos[:, 1], v_pos[:, 2]
        v_arr["r"], v_arr["g"], v_arr["b"] = v_rgb[:, 0], v_rgb[:, 1], v_rgb[:, 2]
    f_dtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_arr = np.empty(len(f_idx), dtype=f_dtype)
    if len(f_idx):
        f_arr["n"] = 3
        f_arr["i0"], f_arr["i1"], f_arr["i2"] = f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]
    with open(ply_out, "wb") as f:
        f.write(hdr)
        v_arr.tofile(f)
        f_arr.tofile(f)

    if len(v_pos) == 0 or len(f_idx) == 0:
        return
    v0, v1, v2 = v_pos[f_idx[:, 0]], v_pos[f_idx[:, 1]], v_pos[f_idx[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    vn = np.zeros_like(v_pos, dtype=np.float32)
    np.add.at(vn, f_idx[:, 0], fn)
    np.add.at(vn, f_idx[:, 1], fn)
    np.add.at(vn, f_idx[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    vp = np.ascontiguousarray(v_pos, dtype=np.float32)
    vn = np.ascontiguousarray(vn, dtype=np.float32)
    rgba = np.empty((len(v_rgb), 4), dtype=np.uint8)
    rgba[:, :3] = v_rgb
    rgba[:, 3] = 255
    fi = np.ascontiguousarray(f_idx.reshape(-1), dtype=np.uint32)
    b_pos, b_norm, b_col, b_idx = vp.tobytes(), vn.tobytes(), rgba.tobytes(), fi.tobytes()
    pad4 = lambda b: b + (b"\x00" * ((4 - len(b) % 4) % 4))
    bp, bn, bc, bi = map(pad4, [b_pos, b_norm, b_col, b_idx])
    blob = bp + bn + bc + bi
    gltf = {
        "asset": {"version": "2.0", "generator": "visloc-rs studio"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.9}, "doubleSided": True}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 3, "material": 0, "mode": 4}]}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(b_pos), "target": 34962},
            {"buffer": 0, "byteOffset": len(bp), "byteLength": len(b_norm), "target": 34962},
            {"buffer": 0, "byteOffset": len(bp) + len(bn), "byteLength": len(b_col), "target": 34962},
            {"buffer": 0, "byteOffset": len(bp) + len(bn) + len(bc), "byteLength": len(b_idx), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(vp), "type": "VEC3", "min": vp.min(axis=0).tolist(), "max": vp.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(vn), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5121, "normalized": True, "count": len(rgba), "type": "VEC4"},
            {"bufferView": 3, "componentType": 5125, "count": len(fi), "type": "SCALAR"},
        ],
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    with open(glb_out, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(blob)))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A))
        f.write(jb)
        f.write(struct.pack("<II", len(blob), 0x004E4942))
        f.write(blob)


def harvest_and_export_nurec(
    run_id: str,
    radius_m: float = 4.1,
    h_min_m: float = -3.8,
    h_max_m: float = 5.5,
    min_opacity: float = 0.05,
    max_scale_m: float = 0.60,
    recenter_z_up: bool = True,
    harmonizer_mode: str = "temporal",
    selected_class_ids: list[int] | None = None,
    use_spatial_crop: bool = True,
    center_offset_m: list[float] | None = None,
    asset_slug: str = "",
) -> dict[str, Any]:
    """Isolate/clean the 3DGS + 3D Mesh (by YOLO class checkboxes and/or custom 3D crop) and export NuRec OpenUSD."""
    run_root = RUNS_DIR / run_id
    out_dir = run_root / "output" if (run_root / "output" / "scene.ply").is_file() else run_root
    scene_ply = out_dir / "scene.ply"
    if not scene_ply.is_file():
        raise FileNotFoundError(f"scene.ply not found in {out_dir}")

    # Determine clean slug from selected class names (e.g. "tree", "person_bench", "building", or "cropped")
    cls_ids = [int(x) for x in (selected_class_ids or []) if int(x) > 0]
    sem_json_p = out_dir / "semantics" / "semantics.json"
    if not asset_slug and cls_ids and sem_json_p.is_file():
        try:
            smeta = json.loads(sem_json_p.read_text(encoding="utf-8"))
            id_to_name = {int(c["id"]): re.sub(r"[^a-zA-Z0-9]+", "_", c["name"].lower()).strip("_") for c in smeta.get("classes", [])}
            picked_names = [id_to_name[cid] for cid in cls_ids if cid in id_to_name and id_to_name[cid]]
            if picked_names:
                asset_slug = "_".join(picked_names)
        except Exception:
            pass
    slug = re.sub(r"[^a-zA-Z0-9_\-]", "_", (asset_slug or "").strip().lower()).strip("_")
    if not slug:
        slug = "cropped" if use_spatial_crop else "full_scene"

    cams = read_colmap_cameras_json(out_dir)
    base_center = np.array(cams["look_at"], dtype=np.float32)
    up_vec = np.array(cams["up"], dtype=np.float32)
    up_vec /= np.linalg.norm(up_vec) or 1.0
    mpu = float(cams["meters_per_unit"])

    # Build orthonormal local frame (east, north, up) around look_at so user X/Y/Z meter offsets are intuitive
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(ref, up_vec))) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    ax_x = np.cross(ref, up_vec)
    ax_x /= np.linalg.norm(ax_x) or 1.0
    ax_y = np.cross(up_vec, ax_x)

    off_m = center_offset_m or [0.0, 0.0, 0.0]
    center = base_center + (off_m[0] * ax_x + off_m[1] * ax_y + off_m[2] * up_vec) / max(mpu, 1e-6)

    with open(scene_ply, "rb") as f:
        hdr_lines = []
        while True:
            line = f.readline().decode("ascii")
            hdr_lines.append(line)
            if line.strip() == "end_header":
                break
        n_total = int([l.split()[2] for l in hdr_lines if l.startswith("element vertex")][0])
        props = [l.split()[2] for l in hdr_lines if l.startswith("property float")]
        sdata = np.fromfile(f, dtype="<f4", count=n_total * len(props)).reshape(n_total, len(props))

    pos = sdata[:, :3]
    i_op = props.index("opacity")
    i_sc = props.index("scale_0")
    i_rt = props.index("rot_0")

    opac = 1.0 / (1.0 + np.exp(-np.clip(sdata[:, i_op], -20.0, 20.0)))
    lin_scales = np.exp(np.clip(sdata[:, i_sc : i_sc + 3], -15.0, 10.0))
    max_s_m = lin_scales.max(axis=1) * mpu

    keep = (opac >= min_opacity) & (max_s_m <= max_scale_m)

    if use_spatial_crop:
        rel = pos - center
        h_coord = rel @ up_vec
        rad_dist = np.linalg.norm(rel - np.outer(h_coord, up_vec), axis=1)
        keep &= (
            (rad_dist <= (radius_m / mpu))
            & (h_coord >= (h_min_m / mpu))
            & (h_coord <= (h_max_m / mpu))
        )

    sem_ply_path = out_dir / "semantics" / "scene_ply_labels.u8"
    if cls_ids and sem_ply_path.is_file():
        ply_labels = np.fromfile(sem_ply_path, dtype=np.uint8)
        if len(ply_labels) == n_total:
            keep &= np.isin(ply_labels, cls_ids)

    harvested = np.ascontiguousarray(sdata[keep].copy())

    # Also update harvested 3D mesh (`harvested_mesh.ply` + `{slug}_mesh.ply` / `.glb`) with the same class/spatial filter!
    full_mesh_ply = out_dir / "mesh.ply"
    kept_mesh_tris = 0
    mesh_ply_name = f"{slug}_mesh.ply"
    mesh_glb_name = f"{slug}_mesh.glb"
    if full_mesh_ply.is_file():
        with open(full_mesh_ply, "rb") as mf:
            mhdr = []
            while True:
                ml = mf.readline().decode("ascii")
                mhdr.append(ml)
                if ml.strip() == "end_header":
                    break
            nv = int([l.split()[2] for l in mhdr if l.startswith("element vertex")][0])
            nf = int([l.split()[2] for l in mhdr if l.startswith("element face")][0])
            vd = np.fromfile(mf, dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]), count=nv)
            fd = np.fromfile(mf, dtype=np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")]), count=nf)
        mpos = np.column_stack([vd["x"], vd["y"], vd["z"]])
        mrgb = np.column_stack([vd["r"], vd["g"], vd["b"]])
        mfaces = np.column_stack([fd["i0"], fd["i1"], fd["i2"]])
        mkeep_v = np.ones(nv, dtype=bool)
        if use_spatial_crop:
            mrel = mpos - center
            mh = mrel @ up_vec
            mrad = np.linalg.norm(mrel - np.outer(mh, up_vec), axis=1)
            mkeep_v &= (mrad <= (radius_m / mpu)) & (mh >= (h_min_m / mpu)) & (mh <= (h_max_m / mpu))
        sem_mesh_path = out_dir / "semantics" / "mesh_ply_labels.u8"
        if cls_ids and sem_mesh_path.is_file():
            mlabels = np.fromfile(sem_mesh_path, dtype=np.uint8)
            if len(mlabels) == nv:
                mkeep_v &= np.isin(mlabels, cls_ids)
        mkeep_f = mkeep_v[mfaces[:, 0]] & mkeep_v[mfaces[:, 1]] & mkeep_v[mfaces[:, 2]]
        sub_f = mfaces[mkeep_f]
        used_v = np.zeros(nv, dtype=bool)
        used_v[sub_f.ravel()] = True
        remap = np.full(nv, -1, dtype=np.int32)
        remap[used_v] = np.arange(used_v.sum(), dtype=np.int32)
        sub_mpos, sub_mrgb, sub_mfaces = mpos[used_v], mrgb[used_v], remap[sub_f]
        kept_mesh_tris = int(len(sub_mfaces))
        canon_mply = out_dir / "harvested_mesh.ply"
        canon_mglb = out_dir / "harvested_mesh.glb"
        write_mesh_ply_and_glb(canon_mply, canon_mglb, sub_mpos, sub_mrgb, sub_mfaces)
        # Also write class-named mesh files on disk (`{slug}_mesh.ply` & `{slug}_mesh.glb`)!
        if canon_mply.is_file():
            shutil.copy2(canon_mply, out_dir / mesh_ply_name)
        if canon_mglb.is_file():
            shutil.copy2(canon_mglb, out_dir / mesh_glb_name)

    # Save in native COLMAP frame first so the WebGL2 viewer overlays it seamlessly with drone cameras
    harvest_view_ply = out_dir / "harvested_scene.ply"
    with open(harvest_view_ply, "wb") as f:
        for l in hdr_lines:
            f.write((f"element vertex {len(harvested)}\n" if l.startswith("element vertex") else l).encode("ascii"))
        harvested.tofile(f)
    shutil.copy2(harvest_view_ply, out_dir / f"{slug}_splat.ply")
    # Refresh harvested splat cache
    cache_h = out_dir / "cache_harvested.splat"
    if cache_h.is_file():
        cache_h.unlink()
    ensure_splat_cache(harvest_view_ply, cache_h)

    # Build NVIDIA Omniverse NuRec Export Bundle (recentered, metric meters, Z-up OpenUSD frame!)
    nurec_dir = out_dir / "nurec_export"
    nurec_dir.mkdir(parents=True, exist_ok=True)

    nurec_splats = harvested.copy()
    if len(nurec_splats) > 0 and recenter_z_up:
        # Construct orthonormal Z-up basis from estimated `up_vec`
        z_axis = up_vec / (np.linalg.norm(up_vec) or 1.0)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(ref, z_axis))) > 0.9:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        x_axis = np.cross(ref, z_axis)
        x_axis /= np.linalg.norm(x_axis) or 1.0
        y_axis = np.cross(z_axis, x_axis)
        R_zup = np.vstack([x_axis, y_axis, z_axis]).astype(np.float32)  # rows map world -> Z-up

        # Recenter so bottom of asset sits on Z = 0 in metric meters
        p_local = (nurec_splats[:, :3] - center) @ R_zup.T * mpu
        z_floor = float(np.percentile(p_local[:, 2], 2.0))
        p_local[:, 2] -= z_floor
        nurec_splats[:, :3] = p_local

        # Scale Gaussian log-scales by ln(meters_per_unit)
        nurec_splats[:, i_sc : i_sc + 3] += math.log(max(mpu, 1e-6))

        # Rotate Gaussian quaternions by R_zup
        # Convert R_zup to quaternion (w, x, y, z)
        tr = float(np.trace(R_zup))
        if tr > 0:
            S = math.sqrt(tr + 1.0) * 2.0
            qw_r = 0.25 * S
            qx_r = (R_zup[2, 1] - R_zup[1, 2]) / S
            qy_r = (R_zup[0, 2] - R_zup[2, 0]) / S
            qz_r = (R_zup[1, 0] - R_zup[0, 1]) / S
        else:
            qw_r, qx_r, qy_r, qz_r = 1.0, 0.0, 0.0, 0.0
        q_orig = nurec_splats[:, i_rt : i_rt + 4]
        qn = np.linalg.norm(q_orig, axis=1, keepdims=True)
        q_orig = q_orig / np.maximum(qn, 1e-8)
        w1, x1, y1, z1 = qw_r, qx_r, qy_r, qz_r
        w2, x2, y2, z2 = q_orig[:, 0], q_orig[:, 1], q_orig[:, 2], q_orig[:, 3]
        nurec_splats[:, i_rt] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        nurec_splats[:, i_rt + 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        nurec_splats[:, i_rt + 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        nurec_splats[:, i_rt + 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    nurec_ply_name = f"{slug}_nurec_3dgs.ply"
    nurec_usda_name = f"{slug}_nurec.usda"
    asset_ply_path = nurec_dir / "asset_harvested_3dgs.ply"
    with open(asset_ply_path, "wb") as f:
        for l in hdr_lines:
            f.write((f"element vertex {len(nurec_splats)}\n" if l.startswith("element vertex") else l).encode("ascii"))
        nurec_splats.tofile(f)
    shutil.copy2(asset_ply_path, nurec_dir / nurec_ply_name)

    # Compute bounding box in metric Z-up meters for OpenUSD extent
    if len(nurec_splats) > 0:
        bmin = nurec_splats[:, :3].min(axis=0).tolist()
        bmax = nurec_splats[:, :3].max(axis=0).tolist()
    else:
        bmin, bmax = [-1.0, -1.0, 0.0], [1.0, 1.0, 2.0]

    harm_flag = (
        "--enable-harmonizer-temporal"
        if harmonizer_mode == "temporal"
        else ("--enable-harmonizer" if harmonizer_mode == "stateless" else "")
    )

    usda_text = f'''#usda 1.0
(
    defaultPrim = "HarvestedAsset"
    metersPerUnit = 1.0
    upAxis = "Z"
    doc = "Harvested 3D Gaussian Splatting asset ({slug}) exported by VisLoc 3DGS & NuRec Studio"
)

def Xform "HarvestedAsset" (
    kind = "component"
    customData = {{
        string nurecAssetType = "GaussianSplat3D"
        string assetClass = "{slug}"
        string sourcePly = "./{nurec_ply_name}"
        int numGaussians = {len(nurec_splats)}
        string harmonizerMode = "{harmonizer_mode}"
    }}
)
{{
    double3 xformOp:translate = (0.0, 0.0, 0.0)
    float3 xformOp:rotateXYZ = (0.0, 0.0, 0.0)
    float3 xformOp:scale = (1.0, 1.0, 1.0)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]

    def Volume "NuRecGaussianVolume" (
        customData = {{
            asset gaussianPlyPath = @./{nurec_ply_name}@
            bool enableHarmonizer = {"true" if harmonizer_mode != "off" else "false"}
            bool temporalConsistency = {"true" if harmonizer_mode == "temporal" else "false"}
        }}
    )
    {{
        float3[] extent = [({bmin[0]:.4f}, {bmin[1]:.4f}, {bmin[2]:.4f}), ({bmax[0]:.4f}, {bmax[1]:.4f}, {bmax[2]:.4f})]
        def OpenVDBAsset "gaussians"
        {{
            asset filePath = @./{nurec_ply_name}@
        }}
    }}
}}
'''
    usda_path = nurec_dir / "asset_nurec.usda"
    usda_path.write_text(usda_text, encoding="utf-8")
    shutil.copy2(usda_path, nurec_dir / nurec_usda_name)

    nurec_cfg = {
        "asset_name": f"{run_id}_{slug}",
        "slug": slug,
        "format": "Inria_3DGS_PLY + OpenUSD",
        "ply_file": nurec_ply_name,
        "usd_stage": nurec_usda_name,
        "mesh_ply_file": mesh_ply_name,
        "mesh_glb_file": mesh_glb_name,
        "num_gaussians": int(len(nurec_splats)),
        "meters_per_unit": 1.0,
        "up_axis": "Z",
        "bounds_meters": {"min": [round(x, 3) for x in bmin], "max": [round(x, 3) for x in bmax]},
        "harvest_parameters": {
            "selected_class_ids": cls_ids,
            "use_spatial_crop": use_spatial_crop,
            "radius_m": radius_m,
            "h_min_m": h_min_m,
            "h_max_m": h_max_m,
            "min_opacity": min_opacity,
            "max_scale_m": max_scale_m,
        },
        "nurec_harmonizer": {
            "backbone": "Cosmos-Predict2",
            "mode": harmonizer_mode,
            "cli_flag": harm_flag,
            "requires_nvidia_cuda_gpu": True,
            "sample_command": f"omni.nurec.render --scene host_world.usd --insert ./{nurec_usda_name} {harm_flag}".strip(),
        },
    }
    cfg_path = nurec_dir / "nurec_harmonizer_config.json"
    cfg_path.write_text(json.dumps(nurec_cfg, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "slug": slug,
        "mesh_ply_name": mesh_ply_name,
        "mesh_glb_name": mesh_glb_name,
        "splat_ply_name": f"{slug}_splat.ply",
        "nurec_ply_name": nurec_ply_name,
        "nurec_usda_name": nurec_usda_name,
        "kept_gaussians": int(len(nurec_splats)),
        "kept_mesh_triangles": kept_mesh_tris,
        "total_gaussians": int(n_total),
        "nurec_dir": str(nurec_dir),
        "files": [
            {"name": nurec_ply_name, "size_mb": round(asset_ply_path.stat().st_size / 1e6, 2)},
            {"name": nurec_usda_name, "size_mb": round(usda_path.stat().st_size / 1e6, 4)},
            {"name": mesh_glb_name, "size_mb": round((out_dir / mesh_glb_name).stat().st_size / 1e6, 2) if (out_dir / mesh_glb_name).is_file() else 0.0},
        ],
        "config": nurec_cfg,
    }


# ---------------------------------------------------------------------------
# Background Reconstruction Job Manager (Upload / Folder -> SfM -> 3DGS -> Mesh)
# ---------------------------------------------------------------------------

class JobManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = False
        self.stage = "idle"
        self.run_id: str | None = None
        self.logs: list[str] = []
        self.error: str | None = None
        self.progress_pct: int = 0

    def log(self, msg: str) -> None:
        with self.lock:
            self.logs.append(msg)
            if len(self.logs) > 400:
                self.logs = self.logs[-400:]

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "active": self.active,
                "stage": self.stage,
                "run_id": self.run_id,
                "progress_pct": self.progress_pct,
                "error": self.error,
                "logs": self.logs[-80:],
            }

    def start_job(
        self,
        run_id: str,
        raw_media_dir: Path,
        compute_mode: str = "auto",
        steps: int = 10_000,
        max_size: int = 1024,
        frame_stride: int = 10,
        generate_mesh: bool = True,
    ) -> None:
        with self.lock:
            if self.active:
                raise RuntimeError("A reconstruction job is already running.")
            self.active = True
            self.stage = "preprocessing"
            self.run_id = run_id
            self.logs = [f"Starting reconstruction '{run_id}' from {raw_media_dir} (mode={compute_mode})"]
            self.error = None
            self.progress_pct = 5

        t = threading.Thread(
            target=self._worker,
            args=(run_id, raw_media_dir, compute_mode, steps, max_size, frame_stride, generate_mesh),
            daemon=True,
        )
        t.start()

    def _worker(
        self,
        run_id: str,
        raw_media_dir: Path,
        compute_mode: str,
        steps: int,
        max_size: int,
        frame_stride: int,
        generate_mesh: bool,
    ) -> None:
        try:
            run_root = RUNS_DIR / run_id
            in_images = run_root / "input_images"
            out_dir = run_root / "output"
            in_images.mkdir(parents=True, exist_ok=True)
            for old in in_images.glob("*"):
                if old.is_file():
                    old.unlink()

            ffmpeg = HARDWARE_INFO["ffmpeg_bin"]
            gsplat = HARDWARE_INFO["gsplat_photos_bin"] or ensure_gsplat_binary()
            if not gsplat:
                raise RuntimeError("gsplat_photos binary not found. Place it in bin/ or compile via cargo.")

            # 1. Extract RGB videos (auto-excluding DJI *_F.MP4 multispectral NDVI streams!)
            videos = [
                p for p in sorted(raw_media_dir.iterdir())
                if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")
                and not p.stem.upper().endswith("_F")
            ]
            photos = [
                p for p in sorted(raw_media_dir.iterdir())
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                and not p.stem.upper().endswith("_F")
            ]

            for v_idx, vid in enumerate(videos):
                if not ffmpeg:
                    raise RuntimeError("ffmpeg is required to extract video frames.")
                # Check sibling SRT for stationary hover frames at start
                start_frame = 0
                srt = vid.with_suffix(".SRT")
                if not srt.is_file():
                    srt = vid.with_suffix(".srt")
                if srt.is_file():
                    txt = srt.read_text(encoding="utf-8", errors="ignore")
                    lats = [float(x) for x in re.findall(r"latitude:\s*([-\d.]+)", txt)]
                    lons = [float(x) for x in re.findall(r"longitude:\s*([-\d.]+)", txt)]
                    if len(lats) > 20:
                        lat0, lon0 = lats[0], lons[0]
                        for idx_f, (la, lo) in enumerate(zip(lats, lons)):
                            dist_m = math.hypot((la - lat0) * 110540, (lo - lon0) * 97000)
                            if dist_m > 0.25:
                                start_frame = max(0, idx_f - 10)
                                break
                self.log(f"Extracting frames from {vid.name} (start_frame={start_frame}, stride={frame_stride})...")
                vf_expr = f"select='gte(n\\,{start_frame})*not(mod(n-{start_frame}\\,{frame_stride}))'"
                cmd = [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(vid), "-vf", vf_expr, "-fps_mode", "passthrough",
                    "-frame_pts", "1", "-q:v", "2",
                    str(in_images / f"v{v_idx:02d}_%06d.jpg"),
                ]
                subprocess.run(cmd, check=True)

            # Copy photos (undistort if DJI DewarpData XMP is present and cv2 is installed)
            for p_idx, ph in enumerate(photos):
                raw_bytes = ph.read_bytes()
                m_dewarp = re.search(rb'drone-dji:DewarpData="[^;]+;([^"]+)"', raw_bytes)
                if m_dewarp and videos:
                    try:
                        import cv2
                        vals = [float(x) for x in m_dewarp.group(1).decode("ascii").split(",")]
                        fx_s, fy_s, cx_off, cy_off, k1, k2, p1, p2, k3 = vals[:9]
                        im = cv2.imread(str(ph))
                        if im is not None:
                            hs, ws = im.shape[:2]
                            K_s = np.array([[fx_s, 0, ws / 2.0 + cx_off], [0, fy_s, hs / 2.0 + cy_off], [0, 0, 1]])
                            dist_s = np.array([k1, k2, p1, p2, k3])
                            K_t = np.array([[1327.0, 0, 960.0], [0, 1324.0, 540.0], [0, 0, 1]])
                            m1, m2 = cv2.initUndistortRectifyMap(K_s, dist_s, None, K_t, (1920, 1080), cv2.CV_32FC1)
                            und = cv2.remap(im, m1, m2, interpolation=cv2.INTER_LANCZOS4)
                            cv2.imwrite(str(in_images / f"photo_{p_idx:04d}.jpg"), und, [cv2.IMWRITE_JPEG_QUALITY, 95])
                            self.log(f"Undistorted DJI 20MP still {ph.name} via XMP DewarpData -> 1920x1080")
                            continue
                    except Exception as e:
                        self.log(f"Note: copying {ph.name} directly ({e})")
                shutil.copy2(ph, in_images / f"photo_{p_idx:04d}{ph.suffix.lower()}")

            n_inputs = len(list(in_images.glob("*")))
            if n_inputs < 3:
                raise RuntimeError(f"Need at least 3 valid images/frames (found {n_inputs}).")
            self.log(f"Prepared {n_inputs} input frames. Launching visloc-rs gsplat_photos...")

            with self.lock:
                self.stage = "sfm"
                self.progress_pct = 15

            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)

            args = [
                gsplat,
                "--images", str(in_images),
                "--out", str(out_dir),
                "--max-size", str(max_size),
                "--max-keypoints", "4096" if compute_mode != "cuda_nurec" else "8192",
                "--exhaustive-max", "0",
                "--window", "12",
                "--retrieval", "8",
                "--stream-images",
                "--steps", str(steps),
                "--normal-weight", "0.005",
                "--appearance",
            ]
            if compute_mode == "cpu_only":
                args.append("--cpu")
            if not generate_mesh:
                args.append("--no-mesh")

            proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.rstrip()
                if not s:
                    continue
                if not s.startswith(("TIMING ", "BA_PHASES ", "BA_SOLVE ", "REGISTER ")):
                    self.log(s)
                if s.startswith("sfm done"):
                    with self.lock:
                        self.stage = "training"
                        self.progress_pct = 30
                elif s.startswith("step "):
                    m_st = re.search(r"step\s+(\d+)", s)
                    if m_st and steps > 0:
                        cur = int(m_st.group(1))
                        with self.lock:
                            self.stage = "training"
                            self.progress_pct = min(90, 30 + int(60 * cur / steps))
                elif s.startswith("mesh:"):
                    with self.lock:
                        self.stage = "meshing"
                        self.progress_pct = 95

            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"gsplat_photos exited with code {rc}")

            # Build web splat cache + dataset-frame YOLO detection + initial NuRec harvest
            ensure_splat_cache(out_dir / "scene.ply", out_dir / "cache_full.splat")
            try:
                self.log("Running YOLO on 10 sampled dataset frames to detect scene classes...")
                from app.semantics import detect_dataset_classes_3d
                cams_new = read_colmap_cameras_json(out_dir)
                detect_dataset_classes_3d(out_dir, num_frames=10, meters_per_unit=float(cams_new["meters_per_unit"]))
            except Exception as sem_err:
                self.log(f"Note: automatic YOLO detection deferred ({sem_err})")
            harvest_and_export_nurec(run_id)

            with self.lock:
                self.stage = "done"
                self.progress_pct = 100
                self.active = False
            self.log(f"Completed reconstruction '{run_id}' successfully!")
        except Exception as exc:
            with self.lock:
                self.stage = "error"
                self.error = str(exc)
                self.active = False
            self.log(f"ERROR: {exc}")


JOBS = JobManager()


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------

class StudioHandler(http.server.BaseHTTPRequestHandler):
    server_version = "VisLocNuRecStudio/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Quiet routine static asset logs
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, download_name: str | None = None) -> None:
        if not path.is_file():
            self._send_json({"error": f"File not found: {path.name}"}, status=404)
            return
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix in (".ply", ".splat", ".glb"):
            ctype = "application/octet-stream"
        elif path.suffix == ".usda":
            ctype = "text/plain; charset=utf-8"
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-cache")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile, length=256 * 1024)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if p in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html")
            return
        if p.startswith("/static/"):
            rel = p[len("/static/") :]
            target = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() in target.parents or target == STATIC_DIR.resolve():
                self._send_file(target)
                return

        if p == "/api/hardware":
            self._send_json(HARDWARE_INFO)
            return

        if p == "/api/runs":
            self._send_json({"runs": list_runs()})
            return

        if p == "/api/job":
            self._send_json(JOBS.status())
            return

        m_run = re.match(r"^/api/runs/([a-zA-Z0-9_\-]+)/([a-zA-Z0-9_.\-]+)$", p)
        if m_run:
            run_id, asset = m_run.group(1), m_run.group(2)
            run_root = RUNS_DIR / run_id
            out_dir = run_root / "output" if (run_root / "output" / "scene.ply").is_file() else run_root
            dl = qs.get("download", ["0"])[0] == "1"

            if asset == "cameras.json":
                cams_obj = read_colmap_cameras_json(out_dir)
                # Include local orthonormal basis so frontend custom X/Y/Z crop sliders align identically!
                up_v = np.array(cams_obj["up"], dtype=np.float32)
                up_v /= np.linalg.norm(up_v) or 1.0
                ref_v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                if abs(float(np.dot(ref_v, up_v))) > 0.9:
                    ref_v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                ax_x = np.cross(ref_v, up_v)
                ax_x /= np.linalg.norm(ax_x) or 1.0
                ax_y = np.cross(up_v, ax_x)
                cams_obj["axis_x"] = ax_x.tolist()
                cams_obj["axis_y"] = ax_y.tolist()
                self._send_json(cams_obj)
                return
            if asset == "semantics.json":
                sem_json = out_dir / "semantics" / "semantics.json"
                if sem_json.is_file():
                    self._send_json(json.loads(sem_json.read_text(encoding="utf-8")))
                else:
                    self._send_json({"ok": True, "ready": False, "classes": []})
                return
            if asset == "splat_labels.u8":
                self._send_file(out_dir / "semantics" / "cache_full_labels.u8")
                return
            if asset == "mesh_labels.u8":
                self._send_file(out_dir / "semantics" / "mesh_ply_labels.u8")
                return
            if asset == "full.splat":
                cache_p = out_dir / "cache_full.splat"
                ensure_splat_cache(out_dir / "scene.ply", cache_p)
                self._send_file(cache_p)
                return
            if asset == "harvested.splat":
                src = out_dir / "harvested_scene.ply"
                if not src.is_file():
                    src = out_dir / "tree_only_scene.ply"
                if not src.is_file():
                    src = out_dir / "scene.ply"
                cache_p = out_dir / "cache_harvested.splat"
                ensure_splat_cache(src, cache_p)
                self._send_file(cache_p)
                return
            custom_dl_name = re.sub(r"[^a-zA-Z0-9_.\-]", "_", qs.get("filename", [""])[0]).strip("_")
            allowed_files = {
                "scene.ply": out_dir / "scene.ply",
                "harvested_scene.ply": (out_dir / "harvested_scene.ply") if (out_dir / "harvested_scene.ply").is_file() else (out_dir / "tree_only_scene.ply"),
                "tree_only_scene.ply": out_dir / "tree_only_scene.ply",
                "mesh.ply": out_dir / "mesh.ply",
                "mesh.glb": out_dir / "mesh.glb",
                "harvested_mesh.ply": (out_dir / "harvested_mesh.ply") if (out_dir / "harvested_mesh.ply").is_file() else (out_dir / "tree_only_mesh.ply"),
                "harvested_mesh.glb": (out_dir / "harvested_mesh.glb") if (out_dir / "harvested_mesh.glb").is_file() else (out_dir / "tree_only_mesh.glb"),
                "tree_only_mesh.ply": out_dir / "tree_only_mesh.ply",
                "tree_only_mesh.glb": out_dir / "tree_only_mesh.glb",
                "asset_harvested_3dgs.ply": out_dir / "nurec_export" / "asset_harvested_3dgs.ply",
                "asset_nurec.usda": out_dir / "nurec_export" / "asset_nurec.usda",
                "nurec_harmonizer_config.json": out_dir / "nurec_export" / "nurec_harmonizer_config.json",
            }
            if asset in allowed_files:
                dl_name = (custom_dl_name or asset) if dl else None
                self._send_file(allowed_files[asset], download_name=dl_name)
                return
            # Also serve dynamically named `{slug}_mesh.ply/glb`, `{slug}_splat.ply`, `{slug}_nurec.usda`
            if asset.endswith(("_mesh.ply", "_mesh.glb", "_splat.ply")) and (out_dir / asset).is_file():
                self._send_file(out_dir / asset, download_name=(custom_dl_name or asset) if dl else None)
                return
            if asset.endswith(("_nurec_3dgs.ply", "_nurec.usda")) and (out_dir / "nurec_export" / asset).is_file():
                self._send_file(out_dir / "nurec_export" / asset, download_name=(custom_dl_name or asset) if dl else None)
                return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path

        if p == "/api/yolo_detect_dataset":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                run_id = payload["run_id"]
                run_root = RUNS_DIR / run_id
                out_dir = run_root / "output" if (run_root / "output" / "scene.ply").is_file() else run_root
                cams = read_colmap_cameras_json(out_dir)
                mpu = float(cams["meters_per_unit"])
                custom_prompt = str(payload.get("custom_prompt", ""))
                num_frames = int(payload.get("num_frames", 10))
                try:
                    from app.semantics import detect_dataset_classes_3d
                    res = detect_dataset_classes_3d(
                        out_dir=out_dir,
                        custom_prompt=custom_prompt,
                        num_frames=num_frames,
                        meters_per_unit=mpu,
                    )
                except ImportError:
                    tmp_req = out_dir / "semantics_req.tmp.json"
                    tmp_req.write_text(json.dumps({
                        "out_dir": str(out_dir),
                        "custom_prompt": custom_prompt,
                        "num_frames": num_frames,
                        "meters_per_unit": mpu,
                    }), encoding="utf-8")
                    uv_bin = find_executable("uv", [Path.home() / ".local" / "bin" / "uv.exe"]) or "uv"
                    subprocess.run(
                        [
                            uv_bin, "run",
                            "--with", "scipy",
                            "--with", "ultralytics",
                            "--with", "clip @ git+https://github.com/ultralytics/CLIP.git",
                            "python", str(REPO_ROOT / "app" / "semantics.py"),
                            str(tmp_req),
                        ],
                        check=True,
                        cwd=str(REPO_ROOT),
                    )
                    out_json = tmp_req.with_suffix(".out.json")
                    res = json.loads(out_json.read_text(encoding="utf-8"))
                    tmp_req.unlink(missing_ok=True)
                    out_json.unlink(missing_ok=True)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if p == "/api/harvest":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                res = harvest_and_export_nurec(
                    run_id=payload["run_id"],
                    radius_m=float(payload.get("radius_m", 4.1)),
                    h_min_m=float(payload.get("h_min_m", -3.8)),
                    h_max_m=float(payload.get("h_max_m", 5.5)),
                    min_opacity=float(payload.get("min_opacity", 0.05)),
                    max_scale_m=float(payload.get("max_scale_m", 0.60)),
                    recenter_z_up=bool(payload.get("recenter_z_up", True)),
                    harmonizer_mode=str(payload.get("harmonizer_mode", "temporal")),
                    selected_class_ids=payload.get("selected_class_ids"),
                    use_spatial_crop=bool(payload.get("use_spatial_crop", True)),
                    center_offset_m=payload.get("center_offset_m"),
                    asset_slug=str(payload.get("asset_slug", "")),
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if p == "/api/reconstruct_folder":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                folder = Path(payload["folder_path"])
                if not folder.is_absolute():
                    folder = (REPO_ROOT / folder).resolve()
                if not folder.is_dir():
                    raise FileNotFoundError(f"Folder not found: {folder}")
                run_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", payload.get("run_id") or f"run_{int(time.time())}")
                JOBS.start_job(
                    run_id=run_id,
                    raw_media_dir=folder,
                    compute_mode=str(payload.get("compute_mode", "notebook_wgpu")),
                    steps=int(payload.get("steps", 10000)),
                    max_size=int(payload.get("max_size", 1024)),
                    frame_stride=int(payload.get("frame_stride", 10)),
                    generate_mesh=bool(payload.get("generate_mesh", True)),
                )
                self._send_json({"ok": True, "run_id": run_id})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if p == "/api/upload_and_reconstruct":
            try:
                ctype = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in ctype:
                    raise ValueError("Expected multipart/form-data")
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                msg = BytesParser(policy=email_default_policy).parsebytes(
                    f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + raw_body
                )
                fields: dict[str, str] = {}
                file_parts: list[tuple[str, bytes]] = []
                for part in msg.iter_parts():
                    cd = part.get("Content-Disposition", "")
                    m_name = re.search(r'name="([^"]+)"', cd)
                    if not m_name:
                        continue
                    field_name = m_name.group(1)
                    fname = part.get_filename()
                    payload_bytes = part.get_payload(decode=True) or b""
                    if fname:
                        file_parts.append((os.path.basename(fname), payload_bytes))
                    else:
                        fields[field_name] = payload_bytes.decode("utf-8", errors="replace").strip()

                raw_name = fields.get("run_id") or f"drone_{int(time.time())}"
                run_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(raw_name))
                upload_dir = RUNS_DIR / run_id / "uploaded_raw"
                upload_dir.mkdir(parents=True, exist_ok=True)

                for fname, data_bytes in file_parts:
                    (upload_dir / fname).write_bytes(data_bytes)
                saved = len(file_parts)
                if saved == 0:
                    raise ValueError("No media files uploaded.")

                JOBS.start_job(
                    run_id=run_id,
                    raw_media_dir=upload_dir,
                    compute_mode=str(fields.get("compute_mode") or "notebook_wgpu"),
                    steps=int(fields.get("steps") or 10000),
                    max_size=int(fields.get("max_size") or 1024),
                    frame_stride=int(fields.get("frame_stride") or 10),
                    generate_mesh=(str(fields.get("generate_mesh") or "true").lower() == "true"),
                )
                self._send_json({"ok": True, "run_id": run_id, "uploaded_files": saved})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        self._send_json({"error": "Not found"}, status=404)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    ap = argparse.ArgumentParser(description="VisLoc 3DGS & NuRec Studio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8085)
    ap.add_argument("--open", action="store_true", help="Open browser automatically when ready")
    args = ap.parse_args()

    # Pre-warm splat caches & NuRec bundle for existing runs so UI opens instantaneously
    for r in list_runs():
        out = Path(r["out_dir"])
        if (out / "scene.ply").is_file():
            ensure_splat_cache(out / "scene.ply", out / "cache_full.splat")
        if (out / "tree_only_scene.ply").is_file():
            ensure_splat_cache(out / "tree_only_scene.ply", out / "cache_harvested.splat")
        if not (out / "nurec_export" / "asset_nurec.usda").is_file():
            try:
                harvest_and_export_nurec(r["id"])
            except Exception:
                pass

    srv = ThreadedHTTPServer((args.host, args.port), StudioHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"VisLoc 3DGS & NuRec Studio listening on {url}")
    print(f"Detected GPU: {HARDWARE_INFO['primary_gpu']} (CUDA available: {HARDWARE_INFO['has_cuda']})")
    sys.stdout.flush()
    if args.open:
        import webbrowser
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
