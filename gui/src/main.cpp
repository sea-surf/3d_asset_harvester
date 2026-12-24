#include "vulkan.h"
#include "vk_renderer.h"
#include "scene_io.h"
#include "pipeline_runner.h"
#include "font_roboto.h"

#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <dwmapi.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// ============================================================================
// Camera Math Helpers (Exact parity with WebUI)
// ============================================================================

static void mat3Mul(const float a[9], const float b[9], float out[9]) {
    float r[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i*3+j] = a[i*3]*b[j] + a[i*3+1]*b[3+j] + a[i*3+2]*b[6+j];
    std::memcpy(out, r, sizeof(r));
}

static void rotAxisMat(float x, float y, float z, float ang, float out[9]) {
    float c = std::cos(ang), s = std::sin(ang), t = 1.0f - c;
    out[0] = t*x*x + c;   out[1] = t*x*y - s*z; out[2] = t*x*z + s*y;
    out[3] = t*x*y + s*z; out[4] = t*y*y + c;   out[5] = t*y*z - s*x;
    out[6] = t*x*z - s*y; out[7] = t*y*z + s*x; out[8] = t*z*z + c;
}

static void transpose3(const float m[9], float out[9]) {
    out[0] = m[0]; out[1] = m[3]; out[2] = m[6];
    out[3] = m[1]; out[4] = m[4]; out[5] = m[7];
    out[6] = m[2]; out[7] = m[5]; out[8] = m[8];
}

static void mulMatVec3(const float m[9], const float v[3], float out[3]) {
    out[0] = m[0]*v[0] + m[1]*v[1] + m[2]*v[2];
    out[1] = m[3]*v[0] + m[4]*v[1] + m[5]*v[2];
    out[2] = m[6]*v[0] + m[7]*v[1] + m[8]*v[2];
}

struct OrbitCamera {
    float R[9] = { 1,0,0, 0,1,0, 0,0,1 };
    float C[3] = { 0.0f, 0.0f, -4.0f };
    float dist = 3.0f;
    float fy = 705.0f;
    float baseH = 576.0f;
    float fxRatio = 1.0f;

    void orbit(float dx, float dy) {
        float Rt[9];
        transpose3(R, Rt);
        float T[3] = { C[0] + Rt[2]*dist, C[1] + Rt[5]*dist, C[2] + Rt[8]*dist };
        float Rx[9], Ry[9], Rc[9];
        rotAxisMat(1, 0, 0, dy, Rx);
        rotAxisMat(0, 1, 0, -dx, Ry);
        mat3Mul(Rx, Ry, Rc);
        mat3Mul(Rc, R, R);
        transpose3(R, Rt);
        float backLoc[3] = { 0.0f, 0.0f, -dist }, back[3];
        mulMatVec3(Rt, backLoc, back);
        C[0] = T[0] + back[0]; C[1] = T[1] + back[1]; C[2] = T[2] + back[2];
    }

    void moveLocal(float dx, float dy, float dz) {
        float Rt[9], dLoc[3] = { dx, dy, dz }, d[3];
        transpose3(R, Rt);
        mulMatVec3(Rt, dLoc, d);
        C[0] += d[0]; C[1] += d[1]; C[2] += d[2];
    }

    void centerOn(const float target[3]) {
        float Rt[9];
        transpose3(R, Rt);
        C[0] = target[0] - Rt[2]*dist;
        C[1] = target[1] - Rt[5]*dist;
        C[2] = target[2] - Rt[8]*dist;
    }

    void flipRoll() {
        float Rz[9];
        rotAxisMat(0, 0, 1, 3.1415926535f, Rz);
        mat3Mul(Rz, R, R);
    }
};

// ============================================================================
// Global App State (for GLFW Drag & Drop Callback)
// ============================================================================

struct AppState {
    fs::path workspaceRoot;
    std::vector<RunEntry> runs;
    std::vector<RunEntry> customRuns;
    int activeRunIdx = -1;

    int stage = 1; // 1 = Dataset, 2 = Gaussian Splat, 3 = 3D Mesh
    bool splatsLoadedForRun = false;
    bool meshLoadedForRun = false;

    SceneCameras cams;
    OrbitCamera cam;
    int viewIndex = 0;
    float splatScaleMult = 1.0f;
    int meshShaded = 0;

    std::vector<SemanticClass> detectedClasses;
    std::set<int> selectedClassIds; // empty = All Elements

    // Dataset Stage Inputs
    std::vector<fs::path> stagedFiles;
    char folderBuf[512] = "";
    char runNameBuf[128] = "";
    char yoloPromptBuf[128] = "";
    bool dropHover = false;

    // Floating Toast Pill
    std::string toastText;
    double toastUntilTime = 0.0;

    void showToast(const std::string& msg, double durationSec = 2.4) {
        toastText = msg;
        toastUntilTime = glfwGetTime() + durationSec;
    }

    uint32_t getClassBitmask() const {
        if (selectedClassIds.empty()) return 0xFFFFFFFFu;
        uint32_t mask = 0;
        for (int id : selectedClassIds) {
            if (id >= 0 && id < 31) mask |= (1u << id);
        }
        return mask;
    }

    std::string getSelectionSlug() const {
        if (!selectedClassIds.empty()) {
            std::string s;
            for (const auto& c : detectedClasses) {
                if (selectedClassIds.count(c.id)) {
                    if (!s.empty()) s += "_";
                    for (char ch : c.name) {
                        if (std::isalnum(static_cast<unsigned char>(ch)))
                            s += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                        else if (!s.empty() && s.back() != '_')
                            s += '_';
                    }
                }
            }
            while (!s.empty() && s.back() == '_') s.pop_back();
            if (!s.empty()) return s;
        }
        if (activeRunIdx >= 0 && activeRunIdx < static_cast<int>(runs.size())) {
            return runs[activeRunIdx].id;
        }
        return "scene";
    }
};

static AppState* g_AppPtr = nullptr;

static void glfwDropCallback(GLFWwindow*, int count, const char** paths) {
    if (!g_AppPtr || count <= 0) return;
    std::error_code ec;
    if (count == 1 && fs::is_directory(fs::u8path(paths[0]), ec)) {
        fs::path dir = fs::u8path(paths[0]);
        // Check if user dropped an existing reconstructed scene folder
        if (fs::is_regular_file(dir / "scene.ply", ec) || fs::is_regular_file(dir / "output" / "scene.ply", ec)) {
            fs::path outD = fs::is_regular_file(dir / "output" / "scene.ply", ec) ? (dir / "output") : dir;
            int nv = 0, nf = 0, mv = 0, mt = 0;
            std::vector<std::string> p, h;
            std::streamoff off = 0;
            parsePlyHeaderCounts(outD / "scene.ply", nv, nf, p, h, off);
            if (fs::is_regular_file(outD / "mesh.ply", ec)) parsePlyHeaderCounts(outD / "mesh.ply", mv, mt, p, h, off);
            std::string id = dir.filename().string();
            g_AppPtr->customRuns.push_back({ id, outD, nv, mt });
            g_AppPtr->showToast("Loaded scene folder: " + id);
            return;
        }
        std::string s = dir.string();
        std::snprintf(g_AppPtr->folderBuf, sizeof(g_AppPtr->folderBuf), "%s", s.c_str());
        if (g_AppPtr->runNameBuf[0] == '\0') {
            std::string stem = dir.filename().string();
            std::snprintf(g_AppPtr->runNameBuf, sizeof(g_AppPtr->runNameBuf), "%s", stem.c_str());
        }
        g_AppPtr->stagedFiles.clear();
        g_AppPtr->stage = 1;
        return;
    }

    g_AppPtr->stagedFiles.clear();
    for (int i = 0; i < count; ++i) {
        fs::path p = fs::u8path(paths[i]);
        if (fs::is_regular_file(p, ec)) g_AppPtr->stagedFiles.push_back(p);
    }
    if (!g_AppPtr->stagedFiles.empty() && g_AppPtr->runNameBuf[0] == '\0') {
        std::string stem = g_AppPtr->stagedFiles[0].stem().string();
        std::snprintf(g_AppPtr->runNameBuf, sizeof(g_AppPtr->runNameBuf), "%s", stem.c_str());
    }
    g_AppPtr->stage = 1;
}

// ============================================================================
// Apple HIG Custom Drawing Helpers (Translucent Glass, Shadows, Vector Icons)
// ============================================================================

namespace AppleUI {
    constexpr ImU32 ColGlass        = IM_COL32(28, 28, 31, 224);
    constexpr ImU32 ColGlassTopBar  = IM_COL32(18, 18, 20, 232);
    constexpr ImU32 ColControl      = IM_COL32(255, 255, 255, 16);
    constexpr ImU32 ColControlHover = IM_COL32(255, 255, 255, 28);
    constexpr ImU32 ColControlAct   = IM_COL32(255, 255, 255, 44);
    constexpr ImU32 ColBorder       = IM_COL32(255, 255, 255, 23);
    constexpr ImU32 ColBorderStrong = IM_COL32(255, 255, 255, 38);
    constexpr ImU32 ColText         = IM_COL32(245, 245, 247, 255);
    constexpr ImU32 ColTextSec      = IM_COL32(152, 152, 157, 255);
    constexpr ImU32 ColTextTert     = IM_COL32(99, 99, 102, 255);
    constexpr ImU32 ColAccent       = IM_COL32(10, 132, 255, 255);   // #0A84FF
    constexpr ImU32 ColAccentHover  = IM_COL32(64, 156, 255, 255);   // #409CFF
    constexpr ImU32 ColAccentSoft   = IM_COL32(10, 132, 255, 44);

    static void DrawGlassCard(ImDrawList* dl, ImVec2 pMin, ImVec2 pMax, float radius) {
        // Multi-layer soft ambient shadow
        for (int i = 4; i >= 1; --i) {
            float spread = static_cast<float>(i) * 4.5f;
            float yOff = static_cast<float>(i) * 2.5f;
            int alpha = 28 - i * 5;
            dl->AddRectFilled(
                ImVec2(pMin.x - spread, pMin.y - spread * 0.5f + yOff),
                ImVec2(pMax.x + spread, pMax.y + spread + yOff),
                IM_COL32(0, 0, 0, alpha),
                radius + spread * 0.6f
            );
        }
        dl->AddRectFilled(pMin, pMax, ColGlass, radius);
        dl->AddRect(pMin, pMax, ColBorder, radius, 0, 1.0f);
    }

    static bool Button(const char* id, const char* label, ImVec2 size, bool primary = false, bool disabled = false) {
        ImGui::PushID(id);
        ImVec2 pos = ImGui::GetCursorScreenPos();
        if (size.x <= 0.0f) size.x = ImGui::GetContentRegionAvail().x;
        ImGui::InvisibleButton("##btn", size);
        bool hovered = !disabled && ImGui::IsItemHovered();
        bool active  = !disabled && ImGui::IsItemActive();
        bool clicked = !disabled && ImGui::IsItemClicked();

        ImDrawList* dl = ImGui::GetWindowDrawList();
        ImVec2 pMax(pos.x + size.x, pos.y + size.y);
        float rad = size.y >= 36.0f ? 10.0f : 8.5f;

        ImU32 bg = primary
            ? (active ? IM_COL32(0, 113, 227, 255) : (hovered ? ColAccentHover : ColAccent))
            : (active ? ColControlAct : (hovered ? ColControlHover : ColControl));
        if (disabled) bg = IM_COL32(255, 255, 255, 10);

        dl->AddRectFilled(pos, pMax, bg, rad);
        if (!primary) dl->AddRect(pos, pMax, ColBorder, rad, 0, 1.0f);

        ImVec2 ts = ImGui::CalcTextSize(label);
        ImU32 tc = disabled ? ColTextTert : (primary ? IM_COL32(255, 255, 255, 255) : ColText);
        dl->AddText(ImVec2(pos.x + (size.x - ts.x) * 0.5f, pos.y + (size.y - ts.y) * 0.5f), tc, label);

        ImGui::PopID();
        return clicked;
    }

    static bool PillButton(const char* id, const char* label, bool isSelected = false, float padX = 10.0f, float height = 26.0f) {
        ImGui::PushID(id);
        ImVec2 ts = ImGui::CalcTextSize(label);
        ImVec2 size(ts.x + padX * 2.0f, height);
        ImVec2 pos = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("##pbtn", size);
        bool hovered = ImGui::IsItemHovered();
        bool clicked = ImGui::IsItemClicked();

        ImDrawList* dl = ImGui::GetWindowDrawList();
        ImVec2 pMax(pos.x + size.x, pos.y + size.y);
        if (isSelected) {
            dl->AddRectFilled(pos, pMax, ColControlAct, height * 0.5f);
        } else if (hovered) {
            dl->AddRectFilled(pos, pMax, ColControlHover, height * 0.5f);
        }
        ImU32 tc = isSelected ? IM_COL32(255, 255, 255, 255) : (hovered ? ColText : ColTextSec);
        dl->AddText(ImVec2(pos.x + padX, pos.y + (size.y - ts.y) * 0.5f), tc, label);
        ImGui::PopID();
        return clicked;
    }

    static void DrawCheckmark(ImDrawList* dl, ImVec2 center, float sz, ImU32 col) {
        ImVec2 pts[3] = {
            ImVec2(center.x - sz * 0.45f, center.y + sz * 0.02f),
            ImVec2(center.x - sz * 0.10f, center.y + sz * 0.38f),
            ImVec2(center.x + sz * 0.50f, center.y - sz * 0.35f)
        };
        dl->AddPolyline(pts, 3, col, 0, 1.85f);
    }

    static void DrawRefreshIcon(ImDrawList* dl, ImVec2 c, float r, ImU32 col) {
        dl->PathArcTo(c, r, -2.5f, 0.3f, 14);
        dl->PathStroke(col, 0, 1.5f);
        dl->PathArcTo(c, r, 0.65f, 3.45f, 14);
        dl->PathStroke(col, 0, 1.5f);
        dl->AddTriangleFilled(
            ImVec2(c.x + r + 2.2f, c.y + 0.5f),
            ImVec2(c.x + r - 2.2f, c.y + 0.5f),
            ImVec2(c.x + r, c.y + 3.8f),
            col
        );
        dl->AddTriangleFilled(
            ImVec2(c.x - r - 2.2f, c.y - 0.5f),
            ImVec2(c.x - r + 2.2f, c.y - 0.5f),
            ImVec2(c.x - r, c.y - 3.8f),
            col
        );
    }

    static void DrawSearchIcon(ImDrawList* dl, ImVec2 c, float r, ImU32 col) {
        dl->AddCircle(ImVec2(c.x - 1.2f, c.y - 1.2f), r, col, 16, 1.5f);
        dl->AddLine(ImVec2(c.x + r * 0.55f, c.y + r * 0.55f), ImVec2(c.x + r + 2.5f, c.y + r + 2.5f), col, 1.6f);
    }

    static void DrawPhotoIcon(ImDrawList* dl, ImVec2 c, float w, float h, ImU32 col) {
        ImVec2 pMin(c.x - w * 0.5f, c.y - h * 0.5f);
        ImVec2 pMax(c.x + w * 0.5f, c.y + h * 0.5f);
        dl->AddRect(pMin, pMax, col, 4.0f, 0, 1.5f);
        dl->AddCircle(ImVec2(pMin.x + w * 0.30f, pMin.y + h * 0.34f), 2.3f, col, 12, 1.4f);
        ImVec2 mnt[4] = {
            ImVec2(pMin.x + w * 0.18f, pMax.y - 3.0f),
            ImVec2(pMin.x + w * 0.55f, pMin.y + h * 0.48f),
            ImVec2(pMin.x + w * 0.76f, pMin.y + h * 0.68f),
            ImVec2(pMax.x - 2.0f,      pMin.y + h * 0.54f)
        };
        dl->AddPolyline(mnt, 4, col, 0, 1.5f);
    }

    static void DrawDashedRoundedRect(ImDrawList* dl, ImVec2 pMin, ImVec2 pMax, float radius, ImU32 col) {
        // Subtle dashed border along edges + rounded corners
        const float dash = 6.0f, gap = 4.5f;
        for (float x = pMin.x + radius; x < pMax.x - radius; x += dash + gap) {
            float x2 = std::min(x + dash, pMax.x - radius);
            dl->AddLine(ImVec2(x, pMin.y), ImVec2(x2, pMin.y), col, 1.3f);
            dl->AddLine(ImVec2(x, pMax.y), ImVec2(x2, pMax.y), col, 1.3f);
        }
        for (float y = pMin.y + radius; y < pMax.y - radius; y += dash + gap) {
            float y2 = std::min(y + dash, pMax.y - radius);
            dl->AddLine(ImVec2(pMin.x, y), ImVec2(pMin.x, y2), col, 1.3f);
            dl->AddLine(ImVec2(pMax.x, y), ImVec2(pMax.x, y2), col, 1.3f);
        }
        dl->PathArcTo(ImVec2(pMin.x + radius, pMin.y + radius), radius, 3.14159f, 4.71238f, 6); dl->PathStroke(col, 0, 1.3f);
        dl->PathArcTo(ImVec2(pMax.x - radius, pMin.y + radius), radius, 4.71238f, 6.28318f, 6); dl->PathStroke(col, 0, 1.3f);
        dl->PathArcTo(ImVec2(pMax.x - radius, pMax.y - radius), radius, 0.0f,     1.57079f, 6); dl->PathStroke(col, 0, 1.3f);
        dl->PathArcTo(ImVec2(pMin.x + radius, pMax.y - radius), radius, 1.57079f, 3.14159f, 6); dl->PathStroke(col, 0, 1.3f);
    }
}

// ============================================================================
// Scene Switching & Loading Orchestrator
// ============================================================================

static void setCameraPoseView(AppState& app, VkSceneRenderer& renderer, int idx) {
    if (app.cams.views.empty()) return;
    int n = static_cast<int>(app.cams.views.size());
    app.viewIndex = ((idx % n) + n) % n;
    const auto& v = app.cams.views[app.viewIndex];
    std::memcpy(app.cam.R, v.R, sizeof(v.R));
    std::memcpy(app.cam.C, v.center, sizeof(v.center));
    renderer.markSortDirty();
}

static void ensureStageGeometryLoaded(AppState& app, VkSceneRenderer& renderer) {
    if (app.activeRunIdx < 0 || app.activeRunIdx >= static_cast<int>(app.runs.size())) return;
    const fs::path& outDir = app.runs[app.activeRunIdx].outDir;

    if (app.stage == 2 && !app.splatsLoadedForRun) {
        std::vector<GpuSplat> splats;
        std::vector<float> pos3;
        if (loadSceneSplats(outDir, splats, pos3)) {
            renderer.uploadSplats(splats, std::move(pos3));
            app.splatsLoadedForRun = true;
        }
    } else if (app.stage == 3 && !app.meshLoadedForRun) {
        std::vector<GpuMeshVertex> verts;
        std::vector<uint32_t> idx;
        if (loadSceneMesh(outDir, verts, idx)) {
            renderer.uploadMesh(verts, idx);
            app.meshLoadedForRun = true;
        }
    }
}

static void selectRun(AppState& app, VkSceneRenderer& renderer, PipelineRunner& runner, int idx) {
    if (idx < 0 || idx >= static_cast<int>(app.runs.size())) return;
    app.activeRunIdx = idx;
    app.splatsLoadedForRun = false;
    app.meshLoadedForRun = false;
    app.selectedClassIds.clear();
    app.detectedClasses.clear();
    renderer.clearScene();

    const fs::path& outDir = app.runs[idx].outDir;
    app.cams = readColmapCameras(outDir);
    app.cam.fy = app.cams.fy;
    app.cam.baseH = app.cams.height;
    app.cam.fxRatio = (app.cams.fx > 0.0f ? app.cams.fx : app.cams.fy) / std::max(app.cams.fy, 1.0f);

    if (!app.cams.views.empty()) {
        std::vector<float> dists;
        for (const auto& v : app.cams.views) {
            dists.push_back(std::hypot(
                std::hypot(v.center[0] - app.cams.lookAt[0], v.center[1] - app.cams.lookAt[1]),
                v.center[2] - app.cams.lookAt[2]
            ));
        }
        std::sort(dists.begin(), dists.end());
        app.cam.dist = dists[dists.size() / 2];
        if (app.cam.dist < 0.1f) app.cam.dist = 3.0f;
        setCameraPoseView(app, renderer, static_cast<int>(app.cams.views.size() * 0.15));
    }

    bool hadCached = loadSemanticsJson(outDir, app.detectedClasses);
    ensureStageGeometryLoaded(app, renderer);

    if (!hadCached && app.stage != 1 && !runner.yoloActive.load()) {
        runner.startYoloScan(app.workspaceRoot, outDir, "", app.cams.mpu);
    }
}

static void refreshRunList(AppState& app, VkSceneRenderer& renderer, PipelineRunner& runner, const std::string& preferId = "") {
    app.runs = discoverRuns(app.workspaceRoot, app.customRuns);
    if (app.runs.empty()) {
        app.activeRunIdx = -1;
        return;
    }
    int pick = 0;
    for (int i = 0; i < static_cast<int>(app.runs.size()); ++i) {
        if (!preferId.empty() && app.runs[i].id == preferId) { pick = i; break; }
        if (preferId.empty() && app.runs[i].id == "tree_drone") { pick = i; }
    }
    selectRun(app, renderer, runner, pick);
}

// ============================================================================
// Main Entry Point
// ============================================================================

int main() {
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1340, 820, "Asset Harvester", nullptr, nullptr);
    if (!window) return 1;

#ifdef _WIN32
    HWND hwnd = glfwGetWin32Window(window);
    BOOL useDark = TRUE;
    DwmSetWindowAttribute(hwnd, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &useDark, sizeof(useDark));
    COLORREF captionCol = RGB(18, 18, 20);
    DwmSetWindowAttribute(hwnd, 35 /*DWMWA_CAPTION_COLOR*/, &captionCol, sizeof(captionCol));
#else
    void* hwnd = nullptr;
#endif

    uint32_t extensions_count = 0;
    const char** extensions = glfwGetRequiredInstanceExtensions(&extensions_count);
    SetupVulkan(extensions, extensions_count);

    VkSurfaceKHR surface;
    check_vk_result(glfwCreateWindowSurface(g_Instance, window, g_Allocator, &surface));

    int fbW = 0, fbH = 0;
    glfwGetFramebufferSize(window, &fbW, &fbH);
    ImGui_ImplVulkanH_Window* wd = &g_MainWindowData;
    wd->ClearValue.color = { { 0.051f, 0.051f, 0.059f, 1.0f } };
    SetupVulkanWindow(wd, surface, fbW, fbH);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();

    // Global ImGui polish matching macOS dark glass controls
    ImGuiStyle& st = ImGui::GetStyle();
    st.WindowRounding = 16.0f;
    st.ChildRounding = 10.0f;
    st.FrameRounding = 8.5f;
    st.PopupRounding = 10.0f;
    st.ScrollbarRounding = 99.0f;
    st.GrabRounding = 99.0f;
    st.ScrollbarSize = 6.0f;
    st.WindowBorderSize = 0.0f;
    st.FrameBorderSize = 1.0f;
    st.Colors[ImGuiCol_FrameBg]        = ImVec4(0.0f, 0.0f, 0.0f, 0.30f);
    st.Colors[ImGuiCol_FrameBgHovered] = ImVec4(1.0f, 1.0f, 1.0f, 0.07f);
    st.Colors[ImGuiCol_FrameBgActive]  = ImVec4(0.0f, 0.0f, 0.0f, 0.45f);
    st.Colors[ImGuiCol_Border]         = ImVec4(1.0f, 1.0f, 1.0f, 0.09f);
    st.Colors[ImGuiCol_PopupBg]        = ImVec4(0.12f, 0.12f, 0.14f, 0.97f);
    st.Colors[ImGuiCol_Header]         = ImVec4(0.04f, 0.52f, 1.0f, 0.22f);
    st.Colors[ImGuiCol_HeaderHovered]  = ImVec4(1.0f, 1.0f, 1.0f, 0.10f);
    st.Colors[ImGuiCol_HeaderActive]   = ImVec4(0.04f, 0.52f, 1.0f, 0.32f);
    st.Colors[ImGuiCol_SliderGrab]     = ImVec4(0.95f, 0.95f, 0.97f, 0.95f);
    st.Colors[ImGuiCol_SliderGrabActive] = ImVec4(0.04f, 0.52f, 1.0f, 1.0f);

    // Load multi-size crisp fonts (Windows Segoe UI with embedded Roboto fallback)
    ImFont* fontRegular = nullptr;
    ImFont* fontSemi    = nullptr;
    ImFont* fontSmall   = nullptr;
    ImFont* fontTitle   = nullptr;
    {
        ImFontConfig cfg;
        cfg.OversampleH = 3;
        cfg.OversampleV = 2;
        std::error_code ec;
        fs::path segoeReg  = "C:\\Windows\\Fonts\\segoeui.ttf";
        fs::path segoeSemi = "C:\\Windows\\Fonts\\seguisb.ttf";
        if (fs::is_regular_file(segoeReg, ec)) {
            fontRegular = io.Fonts->AddFontFromFileTTF(segoeReg.string().c_str(), 15.5f, &cfg);
            fontSmall   = io.Fonts->AddFontFromFileTTF(segoeReg.string().c_str(), 13.5f, &cfg);
            fs::path semiP = fs::is_regular_file(segoeSemi, ec) ? segoeSemi : segoeReg;
            fontSemi    = io.Fonts->AddFontFromFileTTF(semiP.string().c_str(), 15.5f, &cfg);
            fontTitle   = io.Fonts->AddFontFromFileTTF(semiP.string().c_str(), 22.0f, &cfg);
        }
        if (!fontRegular) {
            ImFontConfig mcfg;
            mcfg.FontDataOwnedByAtlas = false;
            mcfg.OversampleH = 3;
            mcfg.OversampleV = 2;
            fontRegular = io.Fonts->AddFontFromMemoryTTF(const_cast<uint8_t*>(g_RobotoRegular), sizeof(g_RobotoRegular), 15.0f, &mcfg);
            fontSemi    = fontRegular;
            fontSmall   = io.Fonts->AddFontFromMemoryTTF(const_cast<uint8_t*>(g_RobotoRegular), sizeof(g_RobotoRegular), 13.0f, &mcfg);
            fontTitle   = io.Fonts->AddFontFromMemoryTTF(const_cast<uint8_t*>(g_RobotoRegular), sizeof(g_RobotoRegular), 21.0f, &mcfg);
        }
        io.FontDefault = fontRegular;
    }

    ImGui_ImplGlfw_InitForVulkan(window, true);
    ImGui_ImplVulkan_InitInfo init_info = {};
    init_info.Instance        = g_Instance;
    init_info.PhysicalDevice  = g_PhysicalDevice;
    init_info.Device          = g_Device;
    init_info.QueueFamily     = g_QueueFamily;
    init_info.Queue           = g_Queue;
    init_info.DescriptorPool  = g_DescriptorPool;
    init_info.MinImageCount   = static_cast<uint32_t>(g_MinImageCount);
    init_info.ImageCount      = wd->ImageCount;
    init_info.Allocator       = g_Allocator;
    init_info.CheckVkResultFn = check_vk_result;
    ImGui_ImplVulkan_Init(&init_info, wd->RenderPass);

    {
        VkCommandBuffer command_buffer = wd->Frames[wd->FrameIndex].CommandBuffer;
        VkCommandBufferBeginInfo begin_info = {};
        begin_info.sType  = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags |= VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(command_buffer, &begin_info);
        ImGui_ImplVulkan_CreateFontsTexture(command_buffer);
        VkSubmitInfo end_info = {};
        end_info.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        end_info.commandBufferCount = 1;
        end_info.pCommandBuffers    = &command_buffer;
        vkEndCommandBuffer(command_buffer);
        vkQueueSubmit(g_Queue, 1, &end_info, VK_NULL_HANDLE);
        vkDeviceWaitIdle(g_Device);
        ImGui_ImplVulkan_DestroyFontUploadObjects();
    }

    VkSceneRenderer renderer;
    renderer.init();

    PipelineRunner runner;
    AppState app;
    app.workspaceRoot = findWorkspaceRoot();
    g_AppPtr = &app;
    glfwSetDropCallback(window, glfwDropCallback);

    refreshRunList(app, renderer, runner, "tree_drone");

    double lastTime = glfwGetTime();

    // ========================================================================
    // Main Application Loop
    // ========================================================================
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        double now = glfwGetTime();
        float dt = static_cast<float>(std::min(now - lastTime, 0.1));
        lastTime = now;

        int width = 0, height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        if (width <= 0 || height <= 0) continue;

        if (g_SwapChainRebuild) {
            ImGui_ImplVulkan_SetMinImageCount(static_cast<uint32_t>(g_MinImageCount));
            ImGui_ImplVulkanH_CreateOrResizeWindow(g_Instance, g_PhysicalDevice, g_Device,
                &g_MainWindowData, g_QueueFamily, g_Allocator, width, height, static_cast<uint32_t>(g_MinImageCount));
            g_MainWindowData.FrameIndex = 0;
            g_SwapChainRebuild = false;
        }
        renderer.ensureRenderTarget(width, height);

        // Handle async background pipeline & YOLO completion notifications
        if (!app.customRuns.empty() && app.runs.size() < app.customRuns.size()) {
            refreshRunList(app, renderer, runner, app.customRuns.back().id);
        }
        if (runner.jobJustFinished.exchange(false)) {
            std::string doneId;
            {
                std::lock_guard<std::mutex> lk(runner.mtx);
                doneId = runner.finishedRunId;
            }
            app.stage = 2;
            refreshRunList(app, renderer, runner, doneId);
        }
        if (runner.yoloJustFinished.exchange(false) && app.activeRunIdx >= 0) {
            const fs::path& outDir = app.runs[app.activeRunIdx].outDir;
            loadSemanticsJson(outDir, app.detectedClasses);
            app.selectedClassIds.clear();
            renderer.updateSplatLabelsInPlace(outDir);
            renderer.updateMeshLabelsInPlace(outDir);
            app.showToast("Detected " + std::to_string(app.detectedClasses.size()) + " scene elements");
        }

        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // 3D Viewport Mouse & Keyboard Navigation (when in Stage 2 or 3 and not interacting with UI overlays)
        if (app.stage != 1 && !io.WantTextInput) {
            if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) setCameraPoseView(app, renderer, app.viewIndex + 1);
            if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow))  setCameraPoseView(app, renderer, app.viewIndex - 1);

            float sp = app.cam.dist * 0.65f * dt;
            bool moved = false;
            if (ImGui::IsKeyDown(ImGuiKey_W)) { app.cam.moveLocal(0, 0,  sp); moved = true; }
            if (ImGui::IsKeyDown(ImGuiKey_S)) { app.cam.moveLocal(0, 0, -sp); moved = true; }
            if (ImGui::IsKeyDown(ImGuiKey_A)) { app.cam.moveLocal(-sp, 0, 0); moved = true; }
            if (ImGui::IsKeyDown(ImGuiKey_D)) { app.cam.moveLocal( sp, 0, 0); moved = true; }
            if (ImGui::IsKeyDown(ImGuiKey_Q)) { app.cam.moveLocal(0,  sp, 0); moved = true; }
            if (ImGui::IsKeyDown(ImGuiKey_E)) { app.cam.moveLocal(0, -sp, 0); moved = true; }
            if (moved) renderer.markSortDirty();
        }

        if (app.stage != 1 && !io.WantCaptureMouse) {
            if (io.MouseDown[0] && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
                if (io.KeyShift) {
                    float s = app.cam.dist / (app.cam.fy * std::max(io.DisplaySize.y, 1.0f) / app.cam.baseH);
                    app.cam.moveLocal(-io.MouseDelta.x * s, -io.MouseDelta.y * s, 0.0f);
                } else {
                    app.cam.orbit(io.MouseDelta.x * 0.005f, io.MouseDelta.y * 0.005f);
                }
                renderer.markSortDirty();
            } else if (io.MouseDown[1] && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
                float s = app.cam.dist / (app.cam.fy * std::max(io.DisplaySize.y, 1.0f) / app.cam.baseH);
                app.cam.moveLocal(-io.MouseDelta.x * s, -io.MouseDelta.y * s, 0.0f);
                renderer.markSortDirty();
            }
            if (io.MouseWheel != 0.0f) {
                float step = app.cam.dist * (io.MouseWheel < 0.0f ? 0.1f : -0.1f);
                app.cam.moveLocal(0.0f, 0.0f, -step);
                app.cam.dist = std::max(0.05f, app.cam.dist + step);
                renderer.markSortDirty();
            }
        }

        // Draw Offscreen Vulkan 3D Render Target across Entire Background
        ImDrawList* bgDL = ImGui::GetBackgroundDrawList();
        if (renderer.imguiTextureId) {
            bgDL->AddImage(
                reinterpret_cast<ImTextureID>(renderer.imguiTextureId),
                ImVec2(0, 0),
                io.DisplaySize
            );
        }

        const float winW = io.DisplaySize.x;
        const float winH = io.DisplaySize.y;
        const float topBarH = 52.0f;

        // ====================================================================
        // TOP TRANSLUCENT TOOLBAR (52px)
        // ====================================================================
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(winW, topBarH));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18, 0));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
        ImGui::Begin("##TopToolbar", nullptr,
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(ImVec2(0, 0), ImVec2(winW, topBarH), AppleUI::ColGlassTopBar);
            dl->AddLine(ImVec2(0, topBarH - 1.0f), ImVec2(winW, topBarH - 1.0f), AppleUI::ColBorder, 1.0f);

            // Left: App Title + Dot + Scene Selector
            ImGui::PushFont(fontSemi);
            ImVec2 tSz = ImGui::CalcTextSize("Asset Harvester");
            dl->AddText(ImVec2(18.0f, (topBarH - tSz.y) * 0.5f), AppleUI::ColText, "Asset Harvester");
            ImGui::PopFont();

            float dotX = 18.0f + tSz.x + 12.0f;
            dl->AddCircleFilled(ImVec2(dotX, topBarH * 0.5f), 1.8f, AppleUI::ColTextTert);

            ImGui::SetCursorPos(ImVec2(dotX + 12.0f, (topBarH - 28.0f) * 0.5f));
            ImGui::SetNextItemWidth(165.0f);
            const char* curSceneName = (app.activeRunIdx >= 0 && app.activeRunIdx < static_cast<int>(app.runs.size()))
                ? app.runs[app.activeRunIdx].id.c_str()
                : "No scenes";
            ImGui::PushFont(fontSmall);
            if (ImGui::BeginCombo("##SceneCombo", curSceneName, ImGuiComboFlags_NoArrowButton)) {
                for (int i = 0; i < static_cast<int>(app.runs.size()); ++i) {
                    bool isSel = (i == app.activeRunIdx);
                    if (ImGui::Selectable(app.runs[i].id.c_str(), isSel)) {
                        selectRun(app, renderer, runner, i);
                    }
                }
                ImGui::Separator();
                if (ImGui::Selectable("Open Scene Folder...")) {
                    fs::path dir = openFolderDialog(hwnd);
                    if (!dir.empty()) {
                        const char* pStr = nullptr;
                        std::string u8 = dir.u8string();
                        pStr = u8.c_str();
                        glfwDropCallback(window, 1, &pStr);
                        refreshRunList(app, renderer, runner, dir.filename().string());
                    }
                }
                ImGui::EndCombo();
            }
            // Subtle dropdown chevron inside combo
            {
                ImVec2 rMin = ImGui::GetItemRectMin(), rMax = ImGui::GetItemRectMax();
                float cx = rMax.x - 13.0f, cy = (rMin.y + rMax.y) * 0.5f;
                ImVec2 chv[3] = { ImVec2(cx - 3.5f, cy - 1.5f), ImVec2(cx, cy + 2.0f), ImVec2(cx + 3.5f, cy - 1.5f) };
                dl->AddPolyline(chv, 3, AppleUI::ColTextSec, 0, 1.35f);
            }
            ImGui::PopFont();

            // Center: Apple Segmented Control: Dataset › Gaussian Splat › 3D Mesh
            ImGui::PushFont(fontSmall);
            float segW = 312.0f, segH = 32.0f;
            float segX = (winW - segW) * 0.5f, segY = (topBarH - segH) * 0.5f;
            dl->AddRectFilled(ImVec2(segX, segY), ImVec2(segX + segW, segY + segH), IM_COL32(255, 255, 255, 14), 10.0f);
            dl->AddRect(ImVec2(segX, segY), ImVec2(segX + segW, segY + segH), AppleUI::ColBorder, 10.0f);

            const char* tabs[3] = { "Dataset", "Gaussian Splat", "3D Mesh" };
            float tabWidths[3] = { 84.0f, 118.0f, 84.0f };
            float curX = segX + 4.0f;
            for (int t = 0; t < 3; ++t) {
                ImGui::SetCursorScreenPos(ImVec2(curX, segY + 3.0f));
                ImVec2 bSz(tabWidths[t], segH - 6.0f);
                ImGui::PushID(t);
                ImGui::InvisibleButton("##seg", bSz);
                bool hov = ImGui::IsItemHovered();
                if (ImGui::IsItemClicked()) {
                    app.stage = t + 1;
                    ensureStageGeometryLoaded(app, renderer);
                    if (app.stage != 1 && app.detectedClasses.empty() && !runner.yoloActive.load() && app.activeRunIdx >= 0) {
                        runner.startYoloScan(app.workspaceRoot, app.runs[app.activeRunIdx].outDir, "", app.cams.mpu);
                    }
                }
                ImGui::PopID();

                bool act = (app.stage == t + 1);
                if (act) {
                    dl->AddRectFilled(ImVec2(curX, segY + 3.0f), ImVec2(curX + bSz.x, segY + 3.0f + bSz.y), AppleUI::ColControlAct, 7.0f);
                }
                ImVec2 lSz = ImGui::CalcTextSize(tabs[t]);
                ImU32 col = act ? IM_COL32(255, 255, 255, 255) : (hov ? AppleUI::ColText : AppleUI::ColTextSec);
                dl->AddText(ImVec2(curX + (bSz.x - lSz.x) * 0.5f, segY + (segH - lSz.y) * 0.5f), col, tabs[t]);
                curX += bSz.x;

                if (t < 2) {
                    ImVec2 aSz = ImGui::CalcTextSize(">");
                    dl->AddText(ImVec2(curX + (9.0f - aSz.x) * 0.5f, segY + (segH - aSz.y) * 0.5f), AppleUI::ColTextTert, ">");
                    curX += 9.0f;
                }
            }

            // Right: Scene Metrics Summary
            if (app.activeRunIdx >= 0 && app.activeRunIdx < static_cast<int>(app.runs.size())) {
                const auto& r = app.runs[app.activeRunIdx];
                char metaBuf[96];
                if (r.numMeshTris >= 1000000) {
                    std::snprintf(metaBuf, sizeof(metaBuf), "%dk splats  |  %.1fM tris", r.numGaussians / 1000, r.numMeshTris / 1e6f);
                } else {
                    std::snprintf(metaBuf, sizeof(metaBuf), "%dk splats  |  %dk tris", r.numGaussians / 1000, r.numMeshTris / 1000);
                }
                ImVec2 mSz = ImGui::CalcTextSize(metaBuf);
                dl->AddText(ImVec2(winW - 18.0f - mSz.x, (topBarH - mSz.y) * 0.5f), AppleUI::ColTextSec, metaBuf);
            }
            ImGui::PopFont();
        }
        ImGui::End();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar();

        // ====================================================================
        // STAGE 1: CENTERED MINIMALIST DATASET SHEET
        // ====================================================================
        if (app.stage == 1) {
            bool jobRunning = runner.jobActive.load();
            bool hasJobPanel = jobRunning || !runner.stageText.empty();
            bool hasSceneBar = (app.activeRunIdx >= 0);

            float cardW = 452.0f;
            float cardH = 428.0f + (hasJobPanel ? 68.0f : 0.0f) + (hasSceneBar ? 46.0f : 0.0f);
            float cardX = (winW - cardW) * 0.5f;
            float cardY = topBarH + std::max(20.0f, (winH - topBarH - cardH) * 0.5f);

            ImGui::SetNextWindowPos(ImVec2(cardX, cardY));
            ImGui::SetNextWindowSize(ImVec2(cardW, cardH));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28, 26));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
            ImGui::Begin("##DatasetSheet", nullptr,
                ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar);
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                AppleUI::DrawGlassCard(dl, ImVec2(cardX, cardY), ImVec2(cardX + cardW, cardY + cardH), 20.0f);

                ImGui::PushFont(fontTitle);
                ImGui::TextColored(ImColor(AppleUI::ColText), "Dataset");
                ImGui::PopFont();

                ImGui::PushFont(fontSmall);
                ImGui::PushStyleColor(ImGuiCol_Text, ImColor(AppleUI::ColTextSec).Value);
                ImGui::TextWrapped("Import images or video to reconstruct a 3D Gaussian Splat and surface mesh with automatic object isolation.");
                ImGui::PopStyleColor();
                ImGui::PopFont();

                ImGui::Dummy(ImVec2(0, 10));

                // Interactive Dashed Dropzone
                ImVec2 dzPos = ImGui::GetCursorScreenPos();
                ImVec2 dzSize(ImGui::GetContentRegionAvail().x, 118.0f);
                ImGui::InvisibleButton("##dropzone", dzSize);
                bool dzHov = ImGui::IsItemHovered();
                if (ImGui::IsItemClicked()) {
                    auto picked = openMediaFilesDialog(hwnd);
                    if (!picked.empty()) {
                        app.stagedFiles = std::move(picked);
                        if (app.runNameBuf[0] == '\0') {
                            std::string stem = app.stagedFiles[0].stem().string();
                            std::snprintf(app.runNameBuf, sizeof(app.runNameBuf), "%s", stem.c_str());
                        }
                    }
                }
                ImVec2 dzMax(dzPos.x + dzSize.x, dzPos.y + dzSize.y);
                dl->AddRectFilled(dzPos, dzMax, dzHov ? IM_COL32(10, 132, 255, 16) : IM_COL32(255, 255, 255, 6), 14.0f);
                AppleUI::DrawDashedRoundedRect(dl, dzPos, dzMax, 14.0f, dzHov ? AppleUI::ColAccent : IM_COL32(255, 255, 255, 42));
                AppleUI::DrawPhotoIcon(dl, ImVec2(dzPos.x + dzSize.x * 0.5f, dzPos.y + 34.0f), 26.0f, 20.0f,
                    dzHov ? AppleUI::ColAccent : AppleUI::ColTextSec);

                std::string dzTitle = app.stagedFiles.empty()
                    ? "Drop images or video, or click to browse"
                    : (std::to_string(app.stagedFiles.size()) + (app.stagedFiles.size() == 1 ? " file selected" : " files selected"));
                std::string dzSub = "JPG, PNG, MP4, MOV";
                if (!app.stagedFiles.empty()) {
                    dzSub = app.stagedFiles[0].filename().string();
                    if (app.stagedFiles.size() > 1) dzSub += " +" + std::to_string(app.stagedFiles.size() - 1) + " more";
                }
                ImVec2 t1 = ImGui::CalcTextSize(dzTitle.c_str());
                dl->AddText(ImVec2(dzPos.x + (dzSize.x - t1.x) * 0.5f, dzPos.y + 60.0f), AppleUI::ColText, dzTitle.c_str());
                ImGui::PushFont(fontSmall);
                ImVec2 t2 = ImGui::CalcTextSize(dzSub.c_str());
                dl->AddText(ImVec2(dzPos.x + (dzSize.x - t2.x) * 0.5f, dzPos.y + 83.0f), AppleUI::ColTextTert, dzSub.c_str());
                ImGui::PopFont();

                // "--- or local folder ---" divider
                ImGui::Dummy(ImVec2(0, 8));
                {
                    ImVec2 p = ImGui::GetCursorScreenPos();
                    float w = ImGui::GetContentRegionAvail().x;
                    ImGui::PushFont(fontSmall);
                    const char* orTxt = "or local folder";
                    ImVec2 osz = ImGui::CalcTextSize(orTxt);
                    float midY = p.y + osz.y * 0.5f;
                    dl->AddLine(ImVec2(p.x, midY), ImVec2(p.x + (w - osz.x) * 0.5f - 10.0f, midY), AppleUI::ColBorder);
                    dl->AddText(ImVec2(p.x + (w - osz.x) * 0.5f, p.y), AppleUI::ColTextTert, orTxt);
                    dl->AddLine(ImVec2(p.x + (w + osz.x) * 0.5f + 10.0f, midY), ImVec2(p.x + w, midY), AppleUI::ColBorder);
                    ImGui::Dummy(ImVec2(0, osz.y + 6.0f));
                    ImGui::PopFont();
                }

                // Folder Path + Browse Button
                ImGui::PushFont(fontSmall);
                ImGui::TextColored(ImColor(AppleUI::ColTextSec), "Folder Path");
                ImGui::PopFont();
                float availW = ImGui::GetContentRegionAvail().x;
                ImGui::SetNextItemWidth(availW - 76.0f);
                ImGui::InputTextWithHint("##folder", "assets/drone_imagens_videos", app.folderBuf, sizeof(app.folderBuf));
                ImGui::SameLine(0, 6.0f);
                ImGui::PushFont(fontSmall);
                if (AppleUI::Button("browse_dir", "Browse", ImVec2(70.0f, ImGui::GetFrameHeight()), false, jobRunning)) {
                    fs::path dir = openFolderDialog(hwnd);
                    if (!dir.empty()) {
                        std::string s = dir.string();
                        std::snprintf(app.folderBuf, sizeof(app.folderBuf), "%s", s.c_str());
                        if (app.runNameBuf[0] == '\0') {
                            std::string stem = dir.filename().string();
                            std::snprintf(app.runNameBuf, sizeof(app.runNameBuf), "%s", stem.c_str());
                        }
                    }
                }
                ImGui::PopFont();

                ImGui::Dummy(ImVec2(0, 4));
                ImGui::PushFont(fontSmall);
                ImGui::TextColored(ImColor(AppleUI::ColTextSec), "Scene Name");
                ImGui::PopFont();
                ImGui::SetNextItemWidth(-1);
                ImGui::InputTextWithHint("##scenename", "new_scene", app.runNameBuf, sizeof(app.runNameBuf));

                ImGui::Dummy(ImVec2(0, 10));
                if (AppleUI::Button("btn_reconstruct", "Reconstruct Scene", ImVec2(0, 38.0f), true, jobRunning)) {
                    std::string fStr(app.folderBuf);
                    if (app.stagedFiles.empty() && fStr.empty()) {
                        app.showToast("Drop media files or enter a folder path first.");
                    } else {
                        std::string rName = app.runNameBuf[0] ? app.runNameBuf : "new_scene";
                        runner.startDatasetJob(app.workspaceRoot, rName, app.stagedFiles, fStr.empty() ? fs::path() : fs::path(fStr));
                    }
                }

                // Live Thin Apple Progress Bar
                if (hasJobPanel) {
                    ImGui::Dummy(ImVec2(0, 10));
                    ImVec2 p = ImGui::GetCursorScreenPos();
                    dl->AddLine(p, ImVec2(p.x + ImGui::GetContentRegionAvail().x, p.y), AppleUI::ColBorder);
                    ImGui::Dummy(ImVec2(0, 8));

                    std::string stg, logL;
                    float pct = runner.jobProgress.load();
                    {
                        std::lock_guard<std::mutex> lk(runner.mtx);
                        stg = runner.stageText;
                        logL = runner.lastLogLine;
                    }
                    ImGui::PushFont(fontSmall);
                    ImGui::TextColored(ImColor(AppleUI::ColText), "%s", stg.c_str());
                    char pctBuf[16];
                    std::snprintf(pctBuf, sizeof(pctBuf), "%d%%", static_cast<int>(pct * 100.0f));
                    ImVec2 psz = ImGui::CalcTextSize(pctBuf);
                    ImGui::SameLine(ImGui::GetContentRegionAvail().x - psz.x + 28.0f);
                    ImGui::TextColored(ImColor(AppleUI::ColTextSec), "%s", pctBuf);

                    ImVec2 bMin = ImGui::GetCursorScreenPos();
                    float bw = ImGui::GetContentRegionAvail().x;
                    dl->AddRectFilled(bMin, ImVec2(bMin.x + bw, bMin.y + 4.0f), IM_COL32(255, 255, 255, 20), 99.0f);
                    dl->AddRectFilled(bMin, ImVec2(bMin.x + bw * std::clamp(pct, 0.0f, 1.0f), bMin.y + 4.0f), AppleUI::ColAccent, 99.0f);
                    ImGui::Dummy(ImVec2(0, 8));
                    if (!logL.empty()) {
                        ImGui::TextColored(ImColor(AppleUI::ColTextTert), "%s", logL.c_str());
                    }
                    ImGui::PopFont();
                }

                // Footer Quick Jump to Active 3D Scene
                if (hasSceneBar) {
                    ImGui::Dummy(ImVec2(0, 8));
                    ImVec2 p = ImGui::GetCursorScreenPos();
                    float w = ImGui::GetContentRegionAvail().x;
                    dl->AddLine(p, ImVec2(p.x + w, p.y), AppleUI::ColBorder);
                    ImGui::Dummy(ImVec2(0, 8));

                    ImGui::PushFont(fontSmall);
                    std::string activeLbl = "Active scene: " + app.runs[app.activeRunIdx].id;
                    ImGui::TextColored(ImColor(AppleUI::ColTextSec), "%s", activeLbl.c_str());
                    const char* jumpTxt = "Open Gaussian Splat ->";
                    ImVec2 jsz = ImGui::CalcTextSize(jumpTxt);
                    ImGui::SameLine(w - jsz.x + 28.0f);
                    ImVec2 jp = ImGui::GetCursorScreenPos();
                    ImGui::InvisibleButton("##jump", ImVec2(jsz.x, jsz.y + 2.0f));
                    bool jHov = ImGui::IsItemHovered();
                    if (ImGui::IsItemClicked()) {
                        app.stage = 2;
                        ensureStageGeometryLoaded(app, renderer);
                    }
                    dl->AddText(jp, jHov ? AppleUI::ColAccentHover : AppleUI::ColAccent, jumpTxt);
                    ImGui::PopFont();
                }
            }
            ImGui::End();
            ImGui::PopStyleColor();
            ImGui::PopStyleVar();
        }

        // ====================================================================
        // STAGES 2 & 3: FLOATING INSPECTOR (YOLO ELEMENTS & EXPORT) + BOTTOM PILL
        // ====================================================================
        if (app.stage != 1) {
            // 1. Right Floating Glass Inspector (width 264px)
            float inspW = 264.0f;
            float inspX = winW - inspW - 16.0f;
            float inspY = topBarH + 16.0f;
            float listRows = static_cast<float>(std::min<size_t>(app.detectedClasses.size() + 1, 8));
            float listH = std::max(72.0f, listRows * 31.0f + 6.0f);
            bool hasYoloMsg = false;
            std::string yoloMsg;
            {
                std::lock_guard<std::mutex> lk(runner.mtx);
                yoloMsg = runner.yoloStatusText;
                hasYoloMsg = !yoloMsg.empty();
            }
            float inspH = 198.0f + listH + (hasYoloMsg ? 22.0f : 0.0f);

            ImGui::SetNextWindowPos(ImVec2(inspX, inspY));
            ImGui::SetNextWindowSize(ImVec2(inspW, inspH));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14, 14));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
            ImGui::Begin("##Inspector", nullptr,
                ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar);
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                AppleUI::DrawGlassCard(dl, ImVec2(inspX, inspY), ImVec2(inspX + inspW, inspY + inspH), 16.0f);

                // Section Header: Elements + Refresh Icon
                ImGui::PushFont(fontSmall);
                ImGui::TextColored(ImColor(AppleUI::ColTextSec), "Elements");
                ImGui::SameLine(inspW - 38.0f);
                ImVec2 rbPos = ImGui::GetCursorScreenPos();
                bool yoloBusy = runner.yoloActive.load();
                ImGui::InvisibleButton("##rescan", ImVec2(24, 20));
                if (!yoloBusy && ImGui::IsItemHovered()) {
                    dl->AddRectFilled(rbPos, ImVec2(rbPos.x + 24, rbPos.y + 20), AppleUI::ColControlHover, 6.0f);
                }
                if (!yoloBusy && ImGui::IsItemClicked() && app.activeRunIdx >= 0) {
                    runner.startYoloScan(app.workspaceRoot, app.runs[app.activeRunIdx].outDir, app.yoloPromptBuf, app.cams.mpu);
                }
                AppleUI::DrawRefreshIcon(dl, ImVec2(rbPos.x + 12.0f, rbPos.y + 10.0f), 5.2f,
                    yoloBusy ? AppleUI::ColTextTert : AppleUI::ColTextSec);

                // Spotlight-style Search / Prompt Input
                ImGui::Dummy(ImVec2(0, 2));
                ImVec2 spPos = ImGui::GetCursorScreenPos();
                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(26.0f, 5.0f));
                ImGui::SetNextItemWidth(-1);
                if (ImGui::InputTextWithHint("##yolo_search", "Detect object (e.g. car, dog)...",
                    app.yoloPromptBuf, sizeof(app.yoloPromptBuf), ImGuiInputTextFlags_EnterReturnsTrue)) {
                    if (!yoloBusy && app.activeRunIdx >= 0) {
                        runner.startYoloScan(app.workspaceRoot, app.runs[app.activeRunIdx].outDir, app.yoloPromptBuf, app.cams.mpu);
                    }
                }
                ImGui::PopStyleVar();
                AppleUI::DrawSearchIcon(dl, ImVec2(spPos.x + 13.0f, spPos.y + 13.0f), 4.2f, AppleUI::ColTextTert);

                if (hasYoloMsg) {
                    ImGui::TextColored(ImColor(AppleUI::ColTextSec), "%s", yoloMsg.c_str());
                }

                // Scrollable YOLO Elements List
                ImGui::Dummy(ImVec2(0, 2));
                ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));
                ImGui::BeginChild("##ElemList", ImVec2(0, listH), false);
                {
                    ImDrawList* cdl = ImGui::GetWindowDrawList();
                    auto drawElemRow = [&](int id, const char* label, ImU32 dotCol, bool selected, const char* rightCount) -> bool {
                        ImGui::PushID(id);
                        ImVec2 rPos = ImGui::GetCursorScreenPos();
                        ImVec2 rSz(ImGui::GetContentRegionAvail().x, 28.0f);
                        ImGui::InvisibleButton("##row", rSz);
                        bool hov = ImGui::IsItemHovered();
                        bool clk = ImGui::IsItemClicked();

                        ImVec2 rMax(rPos.x + rSz.x, rPos.y + rSz.y);
                        if (selected) cdl->AddRectFilled(rPos, rMax, AppleUI::ColAccentSoft, 8.0f);
                        else if (hov) cdl->AddRectFilled(rPos, rMax, AppleUI::ColControl, 8.0f);

                        cdl->AddCircleFilled(ImVec2(rPos.x + 12.0f, rPos.y + rSz.y * 0.5f), 4.0f, dotCol);
                        ImVec2 lsz = ImGui::CalcTextSize(label);
                        cdl->AddText(ImVec2(rPos.x + 25.0f, rPos.y + (rSz.y - lsz.y) * 0.5f),
                            selected ? IM_COL32(255, 255, 255, 255) : AppleUI::ColText, label);

                        if (selected) {
                            AppleUI::DrawCheckmark(cdl, ImVec2(rMax.x - 13.0f, rPos.y + rSz.y * 0.5f), 9.5f, AppleUI::ColAccentHover);
                        } else if (rightCount && rightCount[0]) {
                            ImVec2 csz = ImGui::CalcTextSize(rightCount);
                            cdl->AddText(ImVec2(rMax.x - 8.0f - csz.x, rPos.y + (rSz.y - csz.y) * 0.5f), AppleUI::ColTextTert, rightCount);
                        }
                        ImGui::PopID();
                        return clk;
                    };

                    bool allActive = app.selectedClassIds.empty();
                    if (drawElemRow(0, "All Elements", allActive ? AppleUI::ColAccent : IM_COL32(255, 255, 255, 70), allActive, "")) {
                        app.selectedClassIds.clear();
                    }

                    for (const auto& cls : app.detectedClasses) {
                        bool isSel = app.selectedClassIds.count(cls.id) > 0;
                        char cntBuf[32];
                        if (cls.numGaussians >= 1000) std::snprintf(cntBuf, sizeof(cntBuf), "%.1fk", cls.numGaussians / 1000.0f);
                        else std::snprintf(cntBuf, sizeof(cntBuf), "%d", cls.numGaussians);
                        std::string disp = titleCaseStr(cls.name);
                        if (drawElemRow(cls.id, disp.c_str(), cls.colorRgba, isSel, cntBuf)) {
                            if (isSel) app.selectedClassIds.erase(cls.id);
                            else app.selectedClassIds.insert(cls.id);
                        }
                    }
                }
                ImGui::EndChild();
                ImGui::PopStyleColor();

                // Divider + Export Section
                ImVec2 dPos = ImGui::GetCursorScreenPos();
                dl->AddLine(dPos, ImVec2(dPos.x + ImGui::GetContentRegionAvail().x, dPos.y), AppleUI::ColBorder);
                ImGui::Dummy(ImVec2(0, 6));

                ImGui::TextColored(ImColor(AppleUI::ColTextSec), "Export");
                std::string scopeStr = "Full Scene";
                if (!app.selectedClassIds.empty()) {
                    scopeStr.clear();
                    for (const auto& c : app.detectedClasses) {
                        if (app.selectedClassIds.count(c.id)) {
                            if (!scopeStr.empty()) scopeStr += ", ";
                            scopeStr += titleCaseStr(c.name);
                        }
                    }
                    if (scopeStr.size() > 18) scopeStr = scopeStr.substr(0, 16) + "..";
                }
                ImVec2 ssz = ImGui::CalcTextSize(scopeStr.c_str());
                ImGui::SameLine(inspW - 14.0f - ssz.x);
                ImGui::TextColored(ImColor(AppleUI::ColTextTert), "%s", scopeStr.c_str());

                ImGui::Dummy(ImVec2(0, 2));
                bool hasRun = (app.activeRunIdx >= 0 && app.activeRunIdx < static_cast<int>(app.runs.size()));
                std::string slug = app.getSelectionSlug();

                if (AppleUI::Button("exp_splat", "Export Splat (.ply)", ImVec2(0, 31.0f), app.stage == 2, !hasRun)) {
                    fs::path dst = saveAssetDialog(slug + "_splat.ply", L"3D Gaussian Splat (*.ply)\0*.ply\0", L"ply", hwnd);
                    if (!dst.empty()) {
                        std::string err;
                        if (exportSplatPly(app.runs[app.activeRunIdx].outDir, app.selectedClassIds, dst, err))
                            app.showToast("Exported " + dst.filename().string());
                        else
                            app.showToast("Export failed: " + err);
                    }
                }

                ImGui::Dummy(ImVec2(0, 3));
                float halfW = (ImGui::GetContentRegionAvail().x - 7.0f) * 0.5f;
                if (AppleUI::Button("exp_glb", "Mesh (.glb)", ImVec2(halfW, 31.0f), app.stage == 3, !hasRun)) {
                    fs::path dst = saveAssetDialog(slug + "_mesh.glb", L"glTF Binary Mesh (*.glb)\0*.glb\0", L"glb", hwnd);
                    if (!dst.empty()) {
                        std::string err;
                        if (exportMeshFile(app.runs[app.activeRunIdx].outDir, app.selectedClassIds, dst, true, err))
                            app.showToast("Exported " + dst.filename().string());
                        else
                            app.showToast("Export failed: " + err);
                    }
                }
                ImGui::SameLine(0, 7.0f);
                if (AppleUI::Button("exp_mply", "Mesh (.ply)", ImVec2(halfW, 31.0f), false, !hasRun)) {
                    fs::path dst = saveAssetDialog(slug + "_mesh.ply", L"PLY Surface Mesh (*.ply)\0*.ply\0", L"ply", hwnd);
                    if (!dst.empty()) {
                        std::string err;
                        if (exportMeshFile(app.runs[app.activeRunIdx].outDir, app.selectedClassIds, dst, false, err))
                            app.showToast("Exported " + dst.filename().string());
                        else
                            app.showToast("Export failed: " + err);
                    }
                }
                ImGui::PopFont();
            }
            ImGui::End();
            ImGui::PopStyleColor();
            ImGui::PopStyleVar();

            // 2. Bottom-Center Floating Viewport Control Pill
            float pillW = (app.stage == 2) ? 408.0f : 422.0f;
            float pillH = 38.0f;
            float pillX = (winW - pillW) * 0.5f;
            float pillY = winH - pillH - 20.0f;

            ImGui::SetNextWindowPos(ImVec2(pillX, pillY));
            ImGui::SetNextWindowSize(ImVec2(pillW, pillH));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 6));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
            ImGui::Begin("##ViewportPill", nullptr,
                ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar);
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                AppleUI::DrawGlassCard(dl, ImVec2(pillX, pillY), ImVec2(pillX + pillW, pillY + pillH), 999.0f);

                ImGui::PushFont(fontSmall);
                if (AppleUI::PillButton("prev_cam", "<", false, 8.0f, 26.0f)) {
                    setCameraPoseView(app, renderer, app.viewIndex - 1);
                }
                ImGui::SameLine(0, 4.0f);
                char vcBuf[32];
                int nViews = std::max<int>(1, static_cast<int>(app.cams.views.size()));
                std::snprintf(vcBuf, sizeof(vcBuf), "%d / %d", app.cams.views.empty() ? 1 : (app.viewIndex + 1), nViews);
                ImVec2 vcsz = ImGui::CalcTextSize(vcBuf);
                float slotW = 54.0f;
                ImVec2 cp = ImGui::GetCursorScreenPos();
                dl->AddText(ImVec2(cp.x + (slotW - vcsz.x) * 0.5f, cp.y + (26.0f - vcsz.y) * 0.5f), AppleUI::ColTextSec, vcBuf);
                ImGui::Dummy(ImVec2(slotW, 26.0f));
                ImGui::SameLine(0, 4.0f);
                if (AppleUI::PillButton("next_cam", ">", false, 8.0f, 26.0f)) {
                    setCameraPoseView(app, renderer, app.viewIndex + 1);
                }

                // Vertical Hairline Separator
                ImGui::SameLine(0, 8.0f);
                ImVec2 s1 = ImGui::GetCursorScreenPos();
                dl->AddLine(ImVec2(s1.x, s1.y + 5.0f), ImVec2(s1.x, s1.y + 21.0f), AppleUI::ColBorder);
                ImGui::Dummy(ImVec2(1, 26));
                ImGui::SameLine(0, 8.0f);

                if (AppleUI::PillButton("center_cam", "Center", false, 9.0f, 26.0f)) {
                    float target[3] = { app.cams.lookAt[0], app.cams.lookAt[1], app.cams.lookAt[2] };
                    if (!app.selectedClassIds.empty()) {
                        float sum[3] = {};
                        int cnt = 0;
                        for (const auto& c : app.detectedClasses) {
                            if (app.selectedClassIds.count(c.id)) {
                                sum[0] += c.centroid[0]; sum[1] += c.centroid[1]; sum[2] += c.centroid[2];
                                cnt++;
                            }
                        }
                        if (cnt > 0) {
                            target[0] = sum[0] / cnt; target[1] = sum[1] / cnt; target[2] = sum[2] / cnt;
                        }
                    }
                    app.cam.centerOn(target);
                    renderer.markSortDirty();
                }
                ImGui::SameLine(0, 4.0f);
                if (AppleUI::PillButton("upright_cam", "Upright", false, 9.0f, 26.0f)) {
                    app.cam.flipRoll();
                    renderer.markSortDirty();
                }

                ImGui::SameLine(0, 8.0f);
                ImVec2 s2 = ImGui::GetCursorScreenPos();
                dl->AddLine(ImVec2(s2.x, s2.y + 5.0f), ImVec2(s2.x, s2.y + 21.0f), AppleUI::ColBorder);
                ImGui::Dummy(ImVec2(1, 26));
                ImGui::SameLine(0, 10.0f);

                if (app.stage == 2) {
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(ImColor(AppleUI::ColTextSec), "Scale");
                    ImGui::SameLine(0, 7.0f);
                    ImGui::SetNextItemWidth(74.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4, 3));
                    ImGui::SliderFloat("##scale", &app.splatScaleMult, 0.3f, 1.8f, "");
                    ImGui::PopStyleVar();
                } else {
                    if (AppleUI::PillButton("shd_col", "Color", app.meshShaded == 0, 10.0f, 26.0f)) app.meshShaded = 0;
                    ImGui::SameLine(0, 3.0f);
                    if (AppleUI::PillButton("shd_clay", "Shaded", app.meshShaded == 1, 10.0f, 26.0f)) app.meshShaded = 1;
                }
                ImGui::PopFont();
            }
            ImGui::End();
            ImGui::PopStyleColor();
            ImGui::PopStyleVar();
        }

        // ====================================================================
        // FLOATING TOAST NOTIFICATION PILL
        // ====================================================================
        if (!app.toastText.empty() && now < app.toastUntilTime) {
            ImGui::PushFont(fontSmall);
            ImVec2 tsz = ImGui::CalcTextSize(app.toastText.c_str());
            float tw = tsz.x + 30.0f, th = 32.0f;
            float tx = (winW - tw) * 0.5f, ty = topBarH + 16.0f;
            ImDrawList* fgDL = ImGui::GetForegroundDrawList();
            AppleUI::DrawGlassCard(fgDL, ImVec2(tx, ty), ImVec2(tx + tw, ty + th), 999.0f);
            fgDL->AddText(ImVec2(tx + 15.0f, ty + (th - tsz.y) * 0.5f), AppleUI::ColText, app.toastText.c_str());
            ImGui::PopFont();
        }

        ImGui::Render();
        uint32_t activeMask = app.getClassBitmask();
        FrameRender(wd, ImGui::GetDrawData(), [&](VkCommandBuffer cmd, uint32_t slot) {
            renderer.renderOffscreen(
                cmd, slot, app.stage,
                app.cam.R, app.cam.C,
                app.cam.fy, app.cam.baseH, app.cam.fxRatio,
                app.splatScaleMult, activeMask, app.meshShaded
            );
        });
        FramePresent(wd);
    }

    // Cleanup
    g_AppPtr = nullptr;
    renderer.shutdown();
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    ImGui_ImplVulkanH_DestroyWindow(g_Instance, g_Device, wd, g_Allocator);
    vkDestroyDescriptorPool(g_Device, g_DescriptorPool, g_Allocator);
    vkDestroyDevice(g_Device, g_Allocator);
    vkDestroyInstance(g_Instance, g_Allocator);

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
