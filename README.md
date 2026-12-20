# 3DGS & Mesh Asset Harvester

End-to-end **Drone Images/Videos &rarr; 3D Gaussian Splatting &rarr; 3D Surface Mesh &rarr; Semantic Object Asset Harvester** with a built-in local WebGL2 GUI.

Built on pure-Rust Structure-from-Motion, `wgpu` 3D Gaussian Splatting, and TSDF Surface Nets (`visloc-rs`), paired with multi-view **Ultralytics YOLOE** 2D-to-3D semantic lifting so you can isolate individual objects (such as `[x] tree`, `[x] person`, `[x] building`, `[x] bench`, `[x] van`) and harvest clean 3D meshes (`.glb` / `.ply`) or metric Z-up 3D Gaussian Splatting OpenUSD bundles (`.ply` + `.usda`).

<p align="center">
  <img src="assets/tree/1.imgs.jpg" alt="1. Input drone photo" width="32%">
  <img src="assets/tree/2.gaussian.png" alt="2. Reconstructed 3D Gaussian Splat" width="32%">
  <img src="assets/tree/3.mesh.png" alt="3. Extracted 3D Surface Mesh" width="32%">
</p>
<p align="center">
  <sub>Left: Raw drone capture &middot; Center: Reconstructed 3D Gaussian Splat (<code>scene.ply</code>) &middot; Right: Extracted TSDF 3D Surface Mesh (<code>mesh.ply</code> / <code>mesh.glb</code>)</sub>
</p>

---

## Quick Start (Run From the Get-Go)

### Option A — One-Click Launch with `uv` (Recommended)
If you have [`uv`](https://docs.astral.sh/uv/) installed, **no manual virtual environment setup is required**. From the repository root:

- **Windows:** Double-click **`run_asset_harvester.bat`** (or run `.\run_asset_harvester.bat` in PowerShell / CMD)
- **Linux / macOS:**
  ```bash
  chmod +x run_asset_harvester.sh
  ./run_asset_harvester.sh
  ```

The server starts on **`http://127.0.0.1:8085`** and opens your browser automatically.

### Option B — First-Time Clone Setup with Standard `pip` + `venv`
If you prefer a traditional Python virtual environment without `uv`:

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd visloc-rs

# 2. Create and activate a Python 3.10+ virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install Python dependencies (Git is required for the Ultralytics CLIP package)
pip install -r requirements.txt

# 4. Launch the Asset Harvester GUI
python -m app.server --port 8085 --open
```

---

## Requirements & First-Time Clone Notes

| Requirement | Purpose | First-Time Clone Behavior |
| --- | --- | --- |
| **Python 3.10+** | Runs the local HTTP backend (`app/server.py`) and 2D&rarr;3D YOLO semantic lifter (`app/semantics.py`) | Installed via `uv` automatically or `pip install -r requirements.txt` |
| **Python Packages** (`requirements.txt`) | `numpy`, `scipy`, `opencv-python`, `ultralytics` (`>=8.4.0`), and `clip` | Cached automatically by `uv`, or installed into `.venv` via `pip` |
| **Git** | Needed once when installing `clip @ git+https://github.com/ultralytics/CLIP.git` | Standard `git` CLI on `PATH` |
| **FFmpeg** | Extracts motion-filtered RGB frames when uploading `.MP4` / `.MOV` drone videos | Install `ffmpeg` on `PATH` (or `C:\ffmpeg\ffmpeg.exe` on Windows). Not needed for image-only folders |
| **`gsplat_photos` Binary** | Pure-Rust + `wgpu` SfM, 3DGS trainer, and TSDF mesh extractor | **Auto-downloaded** into `bin/` on your first reconstruction run if not already built locally via Cargo |
| **YOLOE Weights** | `yoloe-11s-seg-pf.pt`, `yoloe-11s-seg.pt`, and `mobileclip_blt.ts` | **Auto-downloaded** into `runs/.models/` the first time semantic class detection runs |
| **Modern Browser** | Chrome, Edge, Firefox, or Safari with **WebGL2** enabled | Renders 3D Gaussian Splats and 3D Meshes interactively |

### Hardware Compatibility (Notebook Mode & NVIDIA CUDA Mode)
- **Notebook / No-NVIDIA-GPU Mode (`wgpu` / CPU):** Works out of the box on laptops with integrated graphics (Intel Iris Xe, AMD Radeon iGPU, Apple Silicon) via `wgpu` (Vulkan / DirectX 12 / Metal), with a strict `--cpu` fallback option.
- **NVIDIA GPU Mode (CUDA + OpenUSD / Harmonizer):** Automatically detected when `nvidia-smi` is present, unlocking higher-density 3DGS presets and exporting metric Z-up OpenUSD stages (`.usda`) + Harmonizer configs (`--enable-harmonizer-temporal`) for external simulation pipelines such as NVIDIA Omniverse NuRec.

---

## The 4 Studio Tabs

1. **`1 · Upload Media`**
   - Upload drone `.JPG`/`.PNG` photos, `.MP4`/`.MOV` orbit videos, and optional DJI `.SRT`/`.MRK` telemetry — or point directly to a local folder (e.g. `assets/drone_imagens_videos`).
   - Automatically skips DJI `*_F.MP4` false-color NDVI streams, trims stationary startup hover frames using `.SRT` GPS logs, and undistorts mechanical-shutter DJI 20 MP stills using embedded XMP `DewarpData`.
   - Switch between **Notebook Mode (No CUDA)** and **NVIDIA GPU (CUDA)** profiles and monitor live progress.
2. **`2 · 3D Gaussian Splat`**
   - Interactive WebGL2 EWA covariance splat viewer with asynchronous Web Worker depth sorting, camera-pose stepping across all recovered drone viewpoints (`◀` / `▶`), Gaussian scale control, and dynamic `{class_name}_splat.ply` saving.
3. **`3 · 3D Mesh`**
   - Interactive WebGL2 3D surface mesh viewer (**Vertex RGB** and **Shaded Geometry** modes), collapsible manual 3D spatial crop sliders (in meters), a dedicated **`Harvest Selected 3D Mesh`** action, and dynamic **`Save {classes}_mesh.glb`** / **`Save {classes}_mesh.ply`** exports.
4. **`4 · Asset Harvester`**
   - Combines **YOLO Detected Class Checkboxes** (run on sampled real dataset frames, lifted to 3D with Z-buffer occlusion checking and KD-Tree outlier pruning) with a customizable **3D Spatial Crop Volume**.
   - Exports clean, recentered, metric Z-up 3D Gaussian Splatting `.ply` files + OpenUSD `.usda` stages alongside harvested `.glb`/`.ply` meshes.

---

## Building the Rust Reconstruction Engine From Source (Optional)

The repository retains the full pure-Rust workspace crates (`crates/`, `pipelines/`, `src/`). If you prefer compiling `gsplat_photos` from source instead of using the auto-downloaded release binary (requires **Rust 1.88+**):

```bash
cargo build --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos
```

`app/server.py` automatically detects binaries built at `target/release/examples/gsplat_photos` (or placed in `bin/`).

---

## Repository Structure Map

```text
.
├── run_asset_harvester.bat       # Windows one-click launcher (starts server & opens browser)
├── run_asset_harvester.sh        # Linux / macOS launcher
├── requirements.txt              # Python dependencies for first-time pip / venv setup
├── README.md                     # Project documentation, setup guide, and structure map
├── Cargo.toml                    # Rust workspace manifest for the SfM / 3DGS / MVS engine
├── Cargo.lock                    # Locked Rust dependency graph
├── rust-toolchain.toml           # Pinned Rust toolchain specification (1.88+)
├── LICENSE-APACHE                # Apache-2.0 license
├── LICENSE-MIT                   # MIT license
│
├── app/                          # Asset Harvester Web GUI & 2D->3D Semantic Lifting App
│   ├── __init__.py
│   ├── server.py                 # HTTP API server, hardware detector, job runner, GLB & OpenUSD exporter
│   ├── semantics.py              # Sampled dataset-frame YOLOE detector & depth-occluded 2D->3D lifter
│   └── static/
│       └── index.html            # 4-tab WebGL2 frontend (Upload, 3D Splat, 3D Mesh, Asset Harvester)
│
├── assets/                       # Sample media & showcase visuals
│   ├── tree/                     # Tracked showcase screenshots (input, 3DGS, 3D mesh)
│   │   ├── 1.imgs.jpg
│   │   ├── 2.gaussian.png
│   │   └── 3.mesh.png
│   └── drone_imagens_videos/     # Local raw drone capture folder (git-ignored >100 MB media)
│
├── crates/                       # Core Rust crates (SfM, wgpu SIFT/BA, 3DGS training/rendering, MVS)
│   ├── ba-gpu/                   # wgpu bundle-adjustment solver
│   ├── core/                     # Camera models, SE(3)/Sim(3) types, geometry primitives
│   ├── dpvo-cuda-runtime/        # Optional CUDA runtime bindings
│   ├── gsplat-core/              # Gaussian scene structures, PLY/.splat/SPZ/SOG I/O, TSDF & Surface Nets
│   ├── gsplat-cpu/               # Reference CPU Gaussian rasterizer
│   ├── gsplat-cuda/              # Optional CUDA 3DGS trainer backend
│   ├── gsplat-render/            # Hand-written wgpu forward/depth Gaussian renderer
│   ├── gsplat-train/             # End-to-end `gsplat_photos` pipeline (SfM -> 3DGS -> TSDF mesh)
│   ├── io/                       # EXIF, COLMAP, and sensor dataset readers/writers
│   ├── mvs/                      # Dense multi-view stereo crate
│   ├── sift-gpu/                 # VLFeat-compatible wgpu SIFT extractor & matcher
│   └── vision/                   # Feature extraction, RANSAC two-view verification, PnP
│
├── pipelines/                    # High-level Rust visual localization & mapping pipelines
│   ├── basalt/                   # Visual-inertial odometry & mapping port
│   ├── fusion/                   # Pose-graph & sensor fusion
│   ├── localization/             # 2D-3D map localization
│   ├── map-localize/             # Map relocalization pipeline
│   ├── mapping/                  # Incremental & global SfM mapping
│   ├── navigation/               # Navigation helpers
│   ├── objects/                  # Multi-object tracking & 3D bounding-box estimation
│   ├── slam/                     # Visual / visual-inertial SLAM & metric scale alignment
│   └── tracking/                 # Sequential feature & pose tracking
│
├── src/                          # Root `visloc-rs` library entry point
├── configs/                      # Camera & pipeline configuration presets
├── examples/                     # Standalone Rust CLI examples
├── tests/                        # Rust workspace integration tests
├── third_party/                  # Third-party license notices
│
├── bin/                          # Prebuilt `gsplat_photos` binary directory (git-ignored, auto-fetched)
└── runs/                         # Local reconstruction outputs & cached YOLO weights (git-ignored)
    ├── .models/                  # Cached YOLOE & MobileCLIP weights
    └── tree_drone/               # Preloaded drone tree reconstruction (scene.ply, mesh.ply, mesh.glb, semantics/)
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
