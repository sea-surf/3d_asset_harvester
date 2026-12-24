# 3DGS & Mesh Asset Harvester: Extracting 3D Assets from Real-World Captures

[![License: MIT](https://img.shields.io/badge/License-MIT-orange)](LICENSE-MIT)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE-APACHE)
[![Backend](https://img.shields.io/badge/Engine-Rust%20%2B%20wgpu%20%2F%20CUDA-dea584?logo=rust)](Cargo.toml)
[![GUI](https://img.shields.io/badge/GUI-WebGL2%20%7C%20Vulkan%20Desktop-3776ab)](gui/README.md)

**3DGS & Mesh Asset Harvester** is an end-to-end local pipeline — available as both a WebGL2 browser app and a standalone native Vulkan desktop GUI — that reconstructs real-world images and drone videos into 3D Gaussian Splats and surface meshes, then isolates semantic 3D object assets automatically using YOLO 2D-to-3D lifting. Built on a modified [visloc-rs](https://github.com/rsasaki0109/visloc-rs) engine and inspired by [NVIDIA Asset Harvester](https://github.com/NVIDIA/asset-harvester).

## Pipeline Overview

Images / Videos ─► 3D Gaussian Splat ─► 3D Surface Mesh ─► YOLO Element Isolation & Export (`.ply`, `.glb`)

<table>
  <tr>
    <th>Reconstructed 3D Gaussian Splat</th>
    <th>YOLO-Extracted 3D Object Asset</th>
  </tr>
  <tr>
    <td><img src="assets/tree/gaussian.png" alt="3D Gaussian Splat" width="420"></td>
    <td><img src="assets/tree/gaussian_select.png" alt="Extracted 3D Asset" width="420"></td>
  </tr>
</table>

## User Guide

Run the pipeline either in your browser on **`http://127.0.0.1:8085`** or as a standalone native desktop app via **[`AssetHarvester.exe`](gui/dist/AssetHarvester.exe)**.

<details>
<summary><b>Web UI Setup</b></summary>

#### Prerequisites

- **Python** 3.10+ (or [`uv`](https://docs.astral.sh/uv/) for zero-setup execution)
- **Git** (required once to install Ultralytics CLIP)
- **FFmpeg** *(optional)* — needed only when importing `.MP4` / `.MOV` videos
- **GPU** — works on laptops via **`wgpu`** (Vulkan / DX12 / Metal) or CPU fallback; **NVIDIA CUDA** is auto-detected when `nvidia-smi` is available
- **Browser** with WebGL2 enabled

> **Note:** The `gsplat_photos` binary (`bin/`) and YOLOE weights (`runs/.models/`) are downloaded automatically on first use.

#### Option A: One-Click Launch with `uv` (Recommended)

```bash
# Windows
.\run_asset_harvester.bat

# Linux / macOS
chmod +x run_asset_harvester.sh
./run_asset_harvester.sh
```

#### Option B: Manual Install (`pip` + `venv`)

```bash
git clone https://github.com/sea-surf/asset_harvester.git
cd asset_harvester

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

pip install -r requirements.txt
python -m app.server --port 8085 --open
```

</details>

<details>
<summary><b>Standalone Desktop GUI</b></summary>

Native **Vulkan + Dear ImGui + GLFW** desktop application mirroring the 3-stage Web UI with zero external runtime DLLs.

- **Download / Run:** Launch [`gui/dist/AssetHarvester.exe`](gui/dist/AssetHarvester.exe) (or portable archive [`gui/dist/AssetHarvester-win64.zip`](gui/dist/AssetHarvester-win64.zip)).
- **Build from Source** *(requires CMake 3.15+, Visual Studio C++17, and the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows))*:
  ```bat
  gui\scripts\build.bat
  ```

</details>

<details>
<summary><b>End-to-End GUI Workflow</b></summary>

1. **Dataset** — Drop `.JPG`/`.PNG` images or `.MP4`/`.MOV` videos (or point to a local folder) to reconstruct the scene automatically.
2. **Gaussian Splat** — Explore the 3D Gaussian Splatting scene in real time, isolate detected scene elements (powered by YOLO running behind the scenes on dataset frames), and export full or isolated `.ply` splats.
3. **3D Mesh** — Inspect the reconstructed 3D surface mesh (`Color` or `Shaded`), isolate the same YOLO-detected elements in real time, and export `.glb` or `.ply` meshes.

</details>

<details>
<summary><b>Repository Structure</b></summary>

```text
asset_harvester/
├── app/
│   ├── server.py                 # HTTP API, job runner, and .ply / .glb exporter
│   ├── semantics.py              # Behind-the-scenes YOLO 2D segmentation & 3D lifting
│   └── static/index.html         # Minimalist 3-stage WebGL2 GUI
├── gui/                          # Standalone native Vulkan + ImGui desktop GUI
│   ├── dist/AssetHarvester.exe   # Prebuilt single-file Windows executable
│   ├── src/main.cpp              # Desktop UI & application loop
│   ├── include/                  # Vulkan 3D renderer, scene I/O, and SPIR-V shaders
│   └── scripts/build.bat         # One-step CMake Release build script
├── assets/
│   └── tree/                     # Showcase screenshots (gaussian.png, gaussian_select.png)
├── crates/                       # Rust SfM, wgpu SIFT/BA, 3DGS training/rendering, MVS
├── pipelines/                    # Rust visual localization, SLAM, and mapping pipelines
├── configs/                      # Camera and pipeline presets
├── run_asset_harvester.bat       # Windows launcher
├── run_asset_harvester.sh        # Linux / macOS launcher
├── requirements.txt              # Python dependencies
├── Cargo.toml                    # Rust workspace manifest
├── LICENSE-MIT
└── LICENSE-APACHE
```

</details>

## License

[MIT License](LICENSE-MIT) and [Apache License 2.0](LICENSE-APACHE).
