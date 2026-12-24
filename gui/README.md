# Asset Harvester — Standalone Desktop GUI

Native **Vulkan + Dear ImGui + GLFW** standalone desktop application mirroring the minimalist Apple-inspired 3-stage WebUI (**Dataset › Gaussian Splat › 3D Mesh**) with embedded SPIR-V shaders and zero external runtime DLL dependencies.

## Features

- **3-Stage Segmented Pipeline:**
  1. **Dataset** — Drag-and-drop images/videos directly from Windows Explorer (or pick a local folder) to run Structure-from-Motion, 3D Gaussian Splatting, TSDF 3D meshing, and automatic behind-the-scenes YOLO object detection.
  2. **Gaussian Splat** — Real-time Vulkan EWA covariance splat renderer with fast back-to-front depth sorting, drone camera pose stepping (`< / >`), orbit/pan/zoom, and Gaussian scale control.
  3. **3D Mesh** — Real-time depth-buffered Vulkan 3D surface mesh renderer (`Color` and `Shaded` lighting modes).
- **Behind-the-Scenes YOLO Element Isolation:** Instant 0-ms GPU bitmask filtering across both **Gaussian Splat** and **3D Mesh** views, plus an open-vocabulary `Detect object...` Spotlight prompt.
- **Native Exports:** Pure C++ exporters with native OS Save dialogs for full or isolated **Splat (`.ply`)**, **Mesh (`.glb`)**, and **Mesh (`.ply`)** assets.

## Download / Standalone Binary

- Standalone single-file executable: `dist/AssetHarvester.exe`
- Portable distribution archive: `dist/AssetHarvester-win64.zip`

## Build from Source

Requires **CMake 3.15+**, **Visual Studio (C++17)**, and the **[Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows)**:

```bat
scripts\build.bat
```

The standalone Release executable is generated at `dist\AssetHarvester.exe`.

## Structure

| Path | Description |
| :--- | :--- |
| `src/main.cpp` | Apple-inspired minimalist desktop UI & application loop |
| `include/vk_renderer.h` | Offscreen Vulkan 3D Gaussian Splat & 3D Mesh renderer |
| `include/scene_io.h` | Pure C++ COLMAP/PLY/Splat loader and `.ply` / `.glb` exporters |
| `include/pipeline_runner.h` | Background reconstruction & silent YOLO dataset scanner |
| `include/shaders_spv.h` | Precompiled SPIR-V bytecode (`shaders/*.vert`, `shaders/*.frag`) |
| `scripts/build.bat` | One-step CMake Release build & `dist/` packager |
