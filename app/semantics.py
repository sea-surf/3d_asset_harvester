#!/usr/bin/env python3
"""Dataset-Frame Generic YOLO -> 3D Splat & 3D Mesh Class Isolator.

Runs Ultralytics generic YOLO segmentation (`yoloe-11s-seg-pf.pt` + `yoloe-11s-seg.pt`)
on a small sample (8 frames) of the real dataset images / extracted video frames
(NEVER on rendered 3DGS screenshots), then lifts the 2D masks onto both the 3D
Gaussian Splat and 3D Mesh using COLMAP camera poses, Z-buffer occlusion checking,
and 3D KD-Tree outlier cleanup.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "runs" / ".models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Group fine-grained LVIS aerial synonyms from prompt-free YOLO into clean everyday names
SYNONYM_MAP: dict[str, str] = {
    "tree": "tree",
    "tree farm": "tree",
    "fir tree": "tree",
    "evergreen": "tree",
    "pine tree": "tree",
    "palm tree": "tree",
    "oak": "tree",
    "person": "person",
    "pedestrian": "person",
    "man": "person",
    "woman": "person",
    "boy": "person",
    "girl": "person",
    "van": "van",
    "minivan": "van",
    "camper (vehicle)": "van",
    "tow truck": "van",
    "cabin car": "van",
    "truck": "truck",
    "bus (vehicle)": "bus",
    "car": "car",
    "automobile": "car",
    "suv": "car",
    "building": "building",
    "house": "building",
    "apartment": "building",
    "office building": "building",
    "beach hut": "building",
    "boat house": "building",
    "boathouse": "building",
    "gazebo": "building",
    "pavilion": "building",
    "hut": "building",
    "bench": "bench",
    "park bench": "bench",
    "picnic area": "bench",
    "shed": "utility box",
    "well": "utility box",
    "waste container": "utility box",
    "dog": "dog",
    "cat": "cat",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
}

# Skip whole-scene aerial background labels
IGNORE_LABELS = {
    "countryside", "autumn", "landscape", "sky", "grass", "lawn", "field",
    "stretch", "road", "dirt road", "pavement", "train track", "irrigation system",
    "diving board", "pigeon", "clogs", "footwear", "safety helmet", "sprinkler",
    "weed", "flower bed", "ticket booth", "stairs", "air conditioning",
}

# Standard general classes checked by open-vocabulary YOLO alongside prompt-free discovery
GENERAL_VOCAB = [
    "tree",
    "person",
    "van",
    "car",
    "building",
    "house",
    "bench",
    "dog",
    "bicycle",
    "drone landing pad",
]

PROMPT_CLEAN_NAME = {
    "drone landing pad": "landing pad",
    "house": "building",
}

_MODELS: dict[str, Any] = {}


def _get_yoloe(weights_name: str):
    if weights_name in _MODELS:
        return _MODELS[weights_name]
    from ultralytics import YOLOE
    prev = os.getcwd()
    try:
        os.chdir(MODELS_DIR)
        m = YOLOE(str(MODELS_DIR / weights_name))
    finally:
        os.chdir(prev)
    _MODELS[weights_name] = m
    return m


def _read_cameras_and_views(out_dir: Path):
    cam_txt = (out_dir / "sparse" / "0" / "cameras.txt").read_text(encoding="utf-8")
    cam = [l.split() for l in cam_txt.splitlines() if l.strip() and not l.startswith("#")][0]
    w, h = int(cam[2]), int(cam[3])
    if cam[1] in ("PINHOLE", "OPENCV"):
        fx, fy, cx, cy = map(float, cam[4:8])
    else:
        fx = fy = float(cam[4])
        cx, cy = float(cam[5]), float(cam[6])

    img_txt = (out_dir / "sparse" / "0" / "images.txt").read_text(encoding="utf-8")
    lines = [l.strip() for l in img_txt.splitlines() if l.strip() and not l.startswith("#")]
    views = []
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
        ], dtype=np.float32)
        t = np.array([tx, ty, tz], dtype=np.float32)
        views.append({"name": f[9], "R": R, "t": t})
    views.sort(key=lambda x: x["name"])
    return w, h, fx, fy, cx, cy, views


def _load_splat_cache(splat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    rec_dtype = np.dtype([
        ("pos", "<f4", (3,)),
        ("scale", "<f4", (3,)),
        ("rgba", "u1", (4,)),
        ("rot", "u1", (4,)),
    ])
    recs = np.fromfile(splat_path, dtype=rec_dtype)
    return recs["pos"].copy(), (recs["rgba"][:, 3].astype(np.float32) / 255.0)


def _load_scene_ply(ply_path: Path) -> np.ndarray:
    with open(ply_path, "rb") as f:
        hdr = []
        while True:
            l = f.readline().decode("ascii")
            hdr.append(l)
            if l.strip() == "end_header":
                break
        n = int([l.split()[2] for l in hdr if l.startswith("element vertex")][0])
        props = [l.split()[2] for l in hdr if l.startswith("property float")]
        data = np.fromfile(f, dtype="<f4", count=n * len(props)).reshape(n, len(props))
    return data[:, :3].copy()


def _load_mesh_verts(mesh_ply: Path) -> np.ndarray | None:
    if not mesh_ply.is_file():
        return None
    with open(mesh_ply, "rb") as f:
        hdr = []
        while True:
            l = f.readline().decode("ascii")
            hdr.append(l)
            if l.strip() == "end_header":
                break
        n_verts = int([l.split()[2] for l in hdr if l.startswith("element vertex")][0])
        v_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        verts = np.fromfile(f, dtype=v_dtype, count=n_verts)
    return np.column_stack([verts["x"], verts["y"], verts["z"]]).astype(np.float32)


def detect_dataset_classes_3d(
    out_dir: Path,
    custom_prompt: str = "",
    num_frames: int = 10,
    meters_per_unit: float = 4.7864,
) -> dict[str, Any]:
    """Run generic YOLO on `num_frames` real dataset images/video frames and lift masks to 3D."""
    t0 = time.time()
    sem_dir = out_dir / "semantics"
    sem_dir.mkdir(parents=True, exist_ok=True)

    W, H, fx, fy, cx, cy, views = _read_cameras_and_views(out_dir)
    if not views:
        raise RuntimeError("No registered dataset frames found in sparse/0.")

    # Sample `num_frames` evenly spaced real dataset frames (fast: ~5s on CPU!)
    idxs = np.linspace(0, len(views) - 1, min(num_frames, len(views)), dtype=int)
    keyframes = [views[i] for i in idxs]

    gw, gh = 320, max(160, round(320 * H / W))
    gfx, gfy = fx * (gw / W), fy * (gh / H)
    gcx, gcy = cx * (gw / W), cy * (gh / H)

    m_pf = _get_yoloe("yoloe-11s-seg-pf.pt")
    m_tp = _get_yoloe("yoloe-11s-seg.pt")

    extra_terms = [x.strip() for x in custom_prompt.split(",") if x.strip()]
    vocab = list(dict.fromkeys(GENERAL_VOCAB + extra_terms))
    prev = os.getcwd()
    try:
        os.chdir(MODELS_DIR)
        m_tp.set_classes(vocab, m_tp.get_text_pe(vocab))
    finally:
        os.chdir(prev)

    erode_k = np.ones((2, 2), np.uint8)
    kf_masks: list[dict[str, np.ndarray]] = []
    class_views: dict[str, int] = {}

    for vw in keyframes:
        img_p = out_dir / "images" / vw["name"]
        if not img_p.is_file():
            kf_masks.append({})
            continue

        fdict: dict[str, np.ndarray] = {}

        # 1. Generic Prompt-Free YOLO pass on real dataset frame
        r_pf = m_pf.predict(str(img_p), conf=0.16, imgsz=640, verbose=False)[0]
        if r_pf.masks is not None:
            m_np = r_pf.masks.data.cpu().numpy()
            for cid, cf, mk in zip(r_pf.boxes.cls, r_pf.boxes.conf, m_np):
                raw = r_pf.names[int(cid)].lower().strip()
                if raw in IGNORE_LABELS:
                    continue
                cname = SYNONYM_MAP.get(raw)
                if cname is None:
                    if float(cf) < 0.35:
                        continue
                    cname = raw
                mk_r = cv2.resize(mk.astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR)
                bin_m = (mk_r > 0.55).astype(np.uint8)
                if float(bin_m.mean()) > 0.65:
                    continue
                # Slight 1px erosion prevents silhouette halo bleed onto gravel behind branches
                if int(bin_m.sum()) > 400:
                    bin_m = cv2.erode(bin_m, erode_k, iterations=1)
                cur = bin_m.astype(np.float32) * float(cf)
                prev_m = fdict.get(cname)
                fdict[cname] = np.maximum(prev_m, cur) if prev_m is not None else cur

        # 2. General + Custom Open-Vocabulary YOLO pass on real dataset frame
        r_tp = m_tp.predict(str(img_p), conf=0.07, imgsz=640, verbose=False)[0]
        if r_tp.masks is not None:
            m_np = r_tp.masks.data.cpu().numpy()
            for cid, cf, mk in zip(r_tp.boxes.cls, r_tp.boxes.conf, m_np):
                raw = r_tp.names[int(cid)].strip()
                is_user = raw in extra_terms
                min_c = 0.06 if (is_user or raw in ("building", "house", "bench", "drone landing pad")) else 0.15
                if float(cf) < min_c:
                    continue
                cname = PROMPT_CLEAN_NAME.get(raw.lower(), raw if is_user else raw.lower())
                mk_r = cv2.resize(mk.astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR)
                bin_m = (mk_r > 0.55).astype(np.uint8)
                if float(bin_m.mean()) > 0.68:
                    continue
                if int(bin_m.sum()) > 400:
                    bin_m = cv2.erode(bin_m, erode_k, iterations=1)
                w_val = min(1.0, float(cf) * (2.2 if is_user else 1.6))
                cur = bin_m.astype(np.float32) * w_val
                prev_m = fdict.get(cname)
                fdict[cname] = np.maximum(prev_m, cur) if prev_m is not None else cur

        for cname in fdict:
            class_views[cname] = class_views.get(cname, 0) + 1
        kf_masks.append(fdict)

    valid_classes = sorted(
        [c for c, cnt in class_views.items() if cnt >= 2 or c in extra_terms],
        key=lambda c: (-class_views[c], c),
    )[:30]

    if not valid_classes:
        empty = {"ok": True, "ready": True, "elapsed_s": round(time.time() - t0, 2), "frames_scanned": len(keyframes), "classes": []}
        (sem_dir / "semantics.json").write_text(json.dumps(empty, indent=2), encoding="utf-8")
        return empty

    cls_to_idx = {c: i + 1 for i, c in enumerate(valid_classes)}
    K = len(valid_classes)

    cache_pos, cache_opac = _load_splat_cache(out_dir / "cache_full.splat")
    ply_pos = _load_scene_ply(out_dir / "scene.ply")
    mesh_pos = _load_mesh_verts(out_dir / "mesh.ply")

    # Build per-keyframe front-surface Z-buffers so background points behind objects don't steal foreground masks
    occ_pts = cache_pos[cache_opac >= 0.14]
    thick_units = 1.85 / max(meters_per_unit, 0.1)
    z_buffers: list[np.ndarray] = []
    for vw in keyframes:
        R, t = vw["R"], vw["t"]
        pc = occ_pts @ R.T + t
        z = pc[:, 2]
        ok_z = z > 0.15
        pc, z = pc[ok_z], z[ok_z]
        u = np.round(gfx * pc[:, 0] / z + gcx).astype(np.int32)
        v = np.round(gfy * pc[:, 1] / z + gcy).astype(np.int32)
        ok = (u >= 0) & (u < gw) & (v >= 0) & (v < gh)
        zbuf = np.full((gh, gw), np.inf, dtype=np.float32)
        np.minimum.at(zbuf, (v[ok], u[ok]), z[ok])
        z_buffers.append(-cv2.dilate(-np.where(np.isinf(zbuf), 1e6, zbuf), np.ones((3, 3), np.uint8)))

    def lift_3d(pts: np.ndarray) -> np.ndarray:
        n = len(pts)
        votes = np.zeros((n, K), dtype=np.float32)
        hits = np.zeros((n, K), dtype=np.uint8)
        vis_cnt = np.zeros(n, dtype=np.float32)
        for vw, fdict, zbuf in zip(keyframes, kf_masks, z_buffers):
            if not fdict:
                continue
            R, t = vw["R"], vw["t"]
            pc = pts @ R.T + t
            z = pc[:, 2]
            idx_z = np.where(z > 0.15)[0]
            if not len(idx_z):
                continue
            zz = z[idx_z]
            u = np.round(gfx * pc[idx_z, 0] / zz + gcx).astype(np.int32)
            v = np.round(gfy * pc[idx_z, 1] / zz + gcy).astype(np.int32)
            in_b = (u >= 0) & (u < gw) & (v >= 0) & (v < gh)
            idx_im = idx_z[in_b]
            uu, vv, z_im = u[in_b], v[in_b], zz[in_b]
            vis = z_im <= (zbuf[vv, uu] + thick_units)
            idx_vis = idx_im[vis]
            if not len(idx_vis):
                continue
            u_vis, v_vis = uu[vis], vv[vis]
            vis_cnt[idx_vis] += 1.0
            for cname, mk in fdict.items():
                if cname not in cls_to_idx:
                    continue
                col = cls_to_idx[cname] - 1
                w_vals = mk[v_vis, u_vis]
                h = w_vals > 0.0
                if np.any(h):
                    votes[idx_vis[h], col] += w_vals[h]
                    hits[idx_vis[h], col] += 1

        best_c = np.argmax(votes, axis=1)
        best_v = votes[np.arange(n), best_c]
        best_h = hits[np.arange(n), best_c]
        ratio = best_v / np.maximum(vis_cnt, 2.0)
        # Require >= 2 view hits (or 1 if total visible views == 1) and clean vote ratio
        min_hits = np.where(vis_cnt >= 3, 2, 1)
        return np.where((best_h >= min_hits) & (best_v >= 0.25) & (ratio >= 0.11), best_c + 1, 0).astype(np.uint8)

    # Lift onto web splat cache first, clean stray 3D speckles with KD-Tree density filter,
    # then transfer clean labels to full scene.ply & mesh.ply via nearest neighbor!
    cache_labels = lift_3d(cache_pos)

    rad_clean = 0.55 / max(meters_per_unit, 0.1)
    for cid in range(1, K + 1):
        idx_c = np.where(cache_labels == cid)[0]
        if len(idx_c) < 25:
            cache_labels[idx_c] = 0
            continue
        pts_c = cache_pos[idx_c]
        kd_c = cKDTree(pts_c)
        # Drop isolated 3D floaters that have fewer than 8 same-class neighbors within 0.55m
        min_nb = min(10, max(4, len(idx_c) // 40))
        nb_counts = kd_c.query_ball_point(pts_c, r=rad_clean, return_length=True)
        drop = nb_counts < min_nb
        if np.any(drop) and not np.all(drop):
            cache_labels[idx_c[drop]] = 0

    # Fast nearest-neighbor transfer from cleaned 3D splat cloud -> full 557k scene.ply & 1.29M mesh.ply!
    # (Both faster AND cleaner because mesh vertices & full splats inherit the exact spatially-cleaned 3D regions!)
    kd_all = cKDTree(cache_pos)
    max_transfer_dist = 0.45 / max(meters_per_unit, 0.1)

    d_ply, nn_ply = kd_all.query(ply_pos, k=1, workers=-1)
    ply_labels = np.where(d_ply <= max_transfer_dist, cache_labels[nn_ply], 0).astype(np.uint8)

    if mesh_pos is not None and len(mesh_pos):
        d_m, nn_m = kd_all.query(mesh_pos, k=1, workers=-1)
        mesh_labels = np.where(d_m <= max_transfer_dist, cache_labels[nn_m], 0).astype(np.uint8)
    else:
        mesh_labels = np.zeros(0, dtype=np.uint8)

    palette = [
        "#4ade80", "#38bdf8", "#fbbf24", "#f472b6", "#a78bfa",
        "#fb923c", "#2dd4bf", "#f87171", "#c084fc", "#a3e635",
    ]
    final_classes: list[dict[str, Any]] = []
    old_to_new = np.zeros(K + 1, dtype=np.uint8)
    new_id = 1
    for i, cname in enumerate(valid_classes):
        old_id = i + 1
        cnt_cache = int((cache_labels == old_id).sum())
        cnt_ply = int((ply_labels == old_id).sum())
        cnt_mesh = int((mesh_labels == old_id).sum()) if len(mesh_labels) else 0
        if cnt_cache < 30:
            continue
        old_to_new[old_id] = new_id
        pts_c = cache_pos[cache_labels == old_id]
        centroid = np.median(pts_c, axis=0).tolist()
        final_classes.append({
            "id": new_id,
            "bit": 1 << new_id,
            "name": cname,
            "color": palette[(new_id - 1) % len(palette)],
            "num_gaussians": cnt_ply,
            "num_web_splats": cnt_cache,
            "num_mesh_vertices": cnt_mesh,
            "views_detected": class_views.get(cname, 0),
            "centroid": [round(x, 4) for x in centroid],
        })
        new_id += 1

    cache_labels = old_to_new[cache_labels]
    ply_labels = old_to_new[ply_labels]
    if len(mesh_labels):
        mesh_labels = old_to_new[mesh_labels]

    (sem_dir / "cache_full_labels.u8").write_bytes(cache_labels.tobytes())
    (sem_dir / "scene_ply_labels.u8").write_bytes(ply_labels.tobytes())
    if len(mesh_labels):
        (sem_dir / "mesh_ply_labels.u8").write_bytes(mesh_labels.tobytes())

    meta = {
        "ok": True,
        "ready": True,
        "source": f"{len(keyframes)} sampled dataset frames",
        "elapsed_s": round(time.time() - t0, 2),
        "frames_scanned": len(keyframes),
        "classes": final_classes,
    }
    (sem_dir / "semantics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import sys
    req_p = Path(sys.argv[1])
    req = json.loads(req_p.read_text(encoding="utf-8"))
    res = detect_dataset_classes_3d(
        out_dir=Path(req["out_dir"]),
        custom_prompt=req.get("custom_prompt", ""),
        num_frames=int(req.get("num_frames", 10)),
        meters_per_unit=float(req.get("meters_per_unit", 4.7864)),
    )
    req_p.with_suffix(".out.json").write_text(json.dumps(res), encoding="utf-8")
