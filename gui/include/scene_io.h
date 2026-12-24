#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

struct alignas(16) GpuSplat {
    float px, py, pz;
    uint32_t classBit;
    float r, g, b, a;
    float c00, c01, c02, c11;
    float c12, c22, pad0, pad1;
};

#pragma pack(push, 1)
struct RawSplatRecord {
    float pos[3];
    float scale[3];
    uint8_t rgba[4];
    uint8_t rot[4];
};
#pragma pack(pop)

struct GpuMeshVertex {
    float px, py, pz;
    float nx, ny, nz;
    uint8_t r, g, b, cls;
};

struct CameraPose {
    std::string name;
    float center[3];
    float R[9]; // row-major 3x3
};

struct SceneCameras {
    float width = 1024.0f;
    float height = 576.0f;
    float fx = 705.0f;
    float fy = 705.0f;
    float lookAt[3] = { 0.0f, 0.0f, 0.0f };
    float up[3] = { 0.0f, -1.0f, 0.0f };
    float mpu = 1.0f;
    std::vector<CameraPose> views;
};

struct SemanticClass {
    int id = 0;
    std::string name;
    uint32_t colorRgba = 0xFF80DE4Au; // ABGR for ImGui IM_COL32
    int numGaussians = 0;
    float centroid[3] = { 0.0f, 0.0f, 0.0f };
};

struct RunEntry {
    std::string id;
    fs::path outDir;
    int numGaussians = 0;
    int numMeshTris = 0;
};

inline fs::path getExecutableDir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0) return fs::path(buf).parent_path();
#endif
    return fs::current_path();
}

inline fs::path findWorkspaceRoot() {
    std::vector<fs::path> seeds = { getExecutableDir(), fs::current_path() };
    for (const auto& seed : seeds) {
        fs::path cur = seed;
        for (int depth = 0; depth < 5; ++depth) {
            std::error_code ec;
            if (fs::is_directory(cur / "runs", ec) || fs::is_regular_file(cur / "app" / "semantics.py", ec)) {
                return cur;
            }
            if (!cur.has_parent_path() || cur.parent_path() == cur) break;
            cur = cur.parent_path();
        }
    }
    fs::path fallback = getExecutableDir();
    std::error_code ec;
    fs::create_directories(fallback / "runs", ec);
    return fallback;
}

inline std::string titleCaseStr(const std::string& s) {
    std::string out = s;
    bool cap = true;
    for (char& c : out) {
        if (c == '_' || c == '-') c = ' ';
        if (std::isspace(static_cast<unsigned char>(c))) {
            cap = true;
        } else if (cap) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            cap = false;
        }
    }
    return out;
}

inline bool parsePlyHeaderCounts(const fs::path& plyPath, int& nVerts, int& nFaces, std::vector<std::string>& floatProps, std::vector<std::string>& headerLines, std::streamoff& dataOffset) {
    nVerts = 0;
    nFaces = 0;
    floatProps.clear();
    headerLines.clear();
    std::ifstream f(plyPath, std::ios::binary);
    if (!f) return false;
    std::string line;
    bool inVert = false;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        headerLines.push_back(line);
        if (line == "end_header") break;
        std::istringstream iss(line);
        std::string a, b, c;
        iss >> a >> b >> c;
        if (a == "element") {
            inVert = (b == "vertex");
            if (b == "vertex") nVerts = std::stoi(c);
            else if (b == "face") nFaces = std::stoi(c);
        } else if (inVert && a == "property" && b == "float") {
            floatProps.push_back(c);
        }
    }
    dataOffset = f.tellg();
    return true;
}

inline std::vector<RunEntry> discoverRuns(const fs::path& rootDir, const std::vector<RunEntry>& customRuns = {}) {
    std::vector<RunEntry> out = customRuns;
    fs::path runsDir = rootDir / "runs";
    std::error_code ec;
    if (!fs::is_directory(runsDir, ec)) return out;

    for (const auto& ent : fs::directory_iterator(runsDir, ec)) {
        if (!ent.is_directory(ec)) continue;
        std::string name = ent.path().filename().string();
        if (name.empty() || name[0] == '.') continue;
        fs::path outDir = fs::is_regular_file(ent.path() / "output" / "scene.ply", ec) ? (ent.path() / "output") : ent.path();
        fs::path scenePly = outDir / "scene.ply";
        if (!fs::is_regular_file(scenePly, ec)) continue;

        int nv = 0, nf = 0;
        std::vector<std::string> props, hdr;
        std::streamoff off = 0;
        parsePlyHeaderCounts(scenePly, nv, nf, props, hdr, off);

        int mVerts = 0, mTris = 0;
        if (fs::is_regular_file(outDir / "mesh.ply", ec)) {
            std::vector<std::string> mp, mh;
            parsePlyHeaderCounts(outDir / "mesh.ply", mVerts, mTris, mp, mh, off);
        }

        bool dup = false;
        for (const auto& c : out) if (c.id == name) dup = true;
        if (!dup) out.push_back({ name, outDir, nv, mTris });
    }
    std::sort(out.begin(), out.end(), [](const RunEntry& a, const RunEntry& b) { return a.id < b.id; });
    return out;
}

inline SceneCameras readColmapCameras(const fs::path& outDir) {
    SceneCameras sc;
    fs::path camFile = outDir / "sparse" / "0" / "cameras.txt";
    fs::path imgFile = outDir / "sparse" / "0" / "images.txt";
    std::error_code ec;
    if (!fs::is_regular_file(camFile, ec) || !fs::is_regular_file(imgFile, ec)) return sc;

    {
        std::ifstream cf(camFile);
        std::string line;
        while (std::getline(cf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            int camId = 0;
            std::string model;
            iss >> camId >> model >> sc.width >> sc.height >> sc.fx;
            if (model == "PINHOLE" || model == "OPENCV") iss >> sc.fy;
            else sc.fy = sc.fx;
            break;
        }
    }

    double A[3][3] = {};
    double b[3] = {};
    double upSum[3] = {};
    int upCnt = 0;

    {
        std::ifstream imf(imgFile);
        std::string line;
        int validLineIdx = 0;
        while (std::getline(imf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            if ((validLineIdx++ % 2) != 0) continue;

            std::istringstream iss(line);
            int imgId = 0, camId = 0;
            double qw, qx, qy, qz, tx, ty, tz;
            std::string name;
            if (!(iss >> imgId >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> camId >> name)) continue;

            double nq = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
            if (nq < 1e-12) nq = 1.0;
            qw /= nq; qx /= nq; qy /= nq; qz /= nq;

            double R[9] = {
                1.0 - 2.0*(qy*qy + qz*qz), 2.0*(qx*qy - qz*qw),       2.0*(qx*qz + qy*qw),
                2.0*(qx*qy + qz*qw),       1.0 - 2.0*(qx*qx + qz*qz), 2.0*(qy*qz - qx*qw),
                2.0*(qx*qz - qy*qw),       2.0*(qy*qz + qx*qw),       1.0 - 2.0*(qx*qx + qy*qy)
            };
            double C[3] = {
                -(R[0]*tx + R[3]*ty + R[6]*tz),
                -(R[1]*tx + R[4]*ty + R[7]*tz),
                -(R[2]*tx + R[5]*ty + R[8]*tz)
            };
            double fwd[3] = { R[6], R[7], R[8] };
            double nf = std::sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
            if (nf > 1e-12) { fwd[0] /= nf; fwd[1] /= nf; fwd[2] /= nf; }

            upSum[0] += -R[3];
            upSum[1] += -R[4];
            upSum[2] += -R[5];
            upCnt++;

            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double p = (r == c ? 1.0 : 0.0) - fwd[r] * fwd[c];
                    A[r][c] += p;
                    b[r] += p * C[c];
                }
            }

            CameraPose cp;
            cp.name = name;
            for (int k = 0; k < 3; ++k) cp.center[k] = static_cast<float>(C[k]);
            for (int k = 0; k < 9; ++k) cp.R[k] = static_cast<float>(R[k]);
            sc.views.push_back(std::move(cp));
        }
    }

    std::sort(sc.views.begin(), sc.views.end(), [](const CameraPose& a, const CameraPose& b) { return a.name < b.name; });

    // Solve 3x3 linear system A * lookAt = b via Cramer's rule
    auto det3 = [](double m[3][3]) {
        return m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1])
             - m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0])
             + m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]);
    };
    double dA = det3(A);
    if (std::abs(dA) > 1e-8) {
        for (int col = 0; col < 3; ++col) {
            double M[3][3];
            std::memcpy(M, A, sizeof(M));
            for (int r = 0; r < 3; ++r) M[r][col] = b[r];
            sc.lookAt[col] = static_cast<float>(det3(M) / dA);
        }
    }

    if (upCnt > 0) {
        double un = std::sqrt(upSum[0]*upSum[0] + upSum[1]*upSum[1] + upSum[2]*upSum[2]);
        if (un > 1e-9) {
            sc.up[0] = static_cast<float>(upSum[0] / un);
            sc.up[1] = static_cast<float>(upSum[1] / un);
            sc.up[2] = static_cast<float>(upSum[2] / un);
        }
    }

    if (!sc.views.empty()) {
        std::vector<float> dists;
        dists.reserve(sc.views.size());
        for (const auto& v : sc.views) {
            float dx = v.center[0] - sc.lookAt[0];
            float dy = v.center[1] - sc.lookAt[1];
            float dz = v.center[2] - sc.lookAt[2];
            dists.push_back(std::sqrt(dx*dx + dy*dy + dz*dz));
        }
        std::sort(dists.begin(), dists.end());
        float rigRad = dists[dists.size() / 2];
        if (outDir.parent_path().filename() == "tree_drone") sc.mpu = 4.7864f;
        else sc.mpu = std::max(1.0f, 10.0f / std::max(rigRad, 0.1f));
    }
    return sc;
}

inline bool buildSplatCacheFromPly(const fs::path& plyPath, const fs::path& cacheOut, size_t maxGaussians = 450000) {
    int n = 0, nFaces = 0;
    std::vector<std::string> props, hdr;
    std::streamoff dataOff = 0;
    if (!parsePlyHeaderCounts(plyPath, n, nFaces, props, hdr, dataOff) || n <= 0) return false;

    auto findProp = [&](const char* target) -> int {
        for (size_t i = 0; i < props.size(); ++i) if (props[i] == target) return static_cast<int>(i);
        return -1;
    };
    int iDc = findProp("f_dc_0"), iOp = findProp("opacity"), iSc = findProp("scale_0"), iRt = findProp("rot_0");
    if (iDc < 0 || iOp < 0 || iSc < 0 || iRt < 0) return false;

    size_t stride = props.size();
    std::vector<float> data(static_cast<size_t>(n) * stride);
    {
        std::ifstream f(plyPath, std::ios::binary);
        f.seekg(dataOff);
        f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    }

    std::vector<std::pair<float, uint32_t>> imp(n);
    for (int i = 0; i < n; ++i) {
        const float* row = &data[static_cast<size_t>(i) * stride];
        float sx = std::exp(std::clamp(row[iSc], -15.0f, 10.0f));
        float sy = std::exp(std::clamp(row[iSc + 1], -15.0f, 10.0f));
        float sz = std::exp(std::clamp(row[iSc + 2], -15.0f, 10.0f));
        float op = 1.0f / (1.0f + std::exp(-std::clamp(row[iOp], -20.0f, 20.0f)));
        imp[i] = { op * sx * sy * sz, static_cast<uint32_t>(i) };
    }
    size_t keepN = std::min(static_cast<size_t>(n), maxGaussians);
    std::partial_sort(imp.begin(), imp.begin() + keepN, imp.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    constexpr float SH_C0 = 0.28209479177387814f;
    std::vector<RawSplatRecord> recs(keepN);
    for (size_t k = 0; k < keepN; ++k) {
        const float* row = &data[static_cast<size_t>(imp[k].second) * stride];
        RawSplatRecord& r = recs[k];
        r.pos[0] = row[0]; r.pos[1] = row[1]; r.pos[2] = row[2];
        r.scale[0] = std::exp(std::clamp(row[iSc], -15.0f, 10.0f));
        r.scale[1] = std::exp(std::clamp(row[iSc + 1], -15.0f, 10.0f));
        r.scale[2] = std::exp(std::clamp(row[iSc + 2], -15.0f, 10.0f));
        float op = 1.0f / (1.0f + std::exp(-std::clamp(row[iOp], -20.0f, 20.0f)));
        for (int c = 0; c < 3; ++c) {
            float v = std::clamp((0.5f + SH_C0 * row[iDc + c]) * 255.0f, 0.0f, 255.0f);
            r.rgba[c] = static_cast<uint8_t>(std::lround(v));
        }
        r.rgba[3] = static_cast<uint8_t>(std::lround(std::clamp(op * 255.0f, 0.0f, 255.0f)));

        float qw = row[iRt], qx = row[iRt + 1], qy = row[iRt + 2], qz = row[iRt + 3];
        float qn = std::max(std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz), 1e-8f);
        float q[4] = { qw / qn, qx / qn, qy / qn, qz / qn };
        for (int c = 0; c < 4; ++c) {
            r.rot[c] = static_cast<uint8_t>(std::lround(std::clamp(q[c] * 128.0f + 128.0f, 0.0f, 255.0f)));
        }
    }

    std::ofstream out(cacheOut, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(recs.data()), static_cast<std::streamsize>(recs.size() * sizeof(RawSplatRecord)));
    return true;
}

inline bool loadSceneSplats(const fs::path& outDir, std::vector<GpuSplat>& outSplats, std::vector<float>& outPos3) {
    fs::path scenePly = outDir / "scene.ply";
    fs::path cacheP = outDir / "cache_full.splat";
    std::error_code ec;
    if (!fs::is_regular_file(cacheP, ec) ||
        (fs::is_regular_file(scenePly, ec) && fs::last_write_time(cacheP, ec) < fs::last_write_time(scenePly, ec))) {
        if (!buildSplatCacheFromPly(scenePly, cacheP)) return false;
    }

    auto fsize = fs::file_size(cacheP, ec);
    size_t n = static_cast<size_t>(fsize / sizeof(RawSplatRecord));
    if (n == 0) return false;

    std::vector<RawSplatRecord> recs(n);
    {
        std::ifstream f(cacheP, std::ios::binary);
        f.read(reinterpret_cast<char*>(recs.data()), static_cast<std::streamsize>(n * sizeof(RawSplatRecord)));
    }

    std::vector<uint8_t> labels;
    fs::path lblPath = outDir / "semantics" / "cache_full_labels.u8";
    if (fs::is_regular_file(lblPath, ec) && fs::file_size(lblPath, ec) == n) {
        labels.resize(n);
        std::ifstream lf(lblPath, std::ios::binary);
        lf.read(reinterpret_cast<char*>(labels.data()), static_cast<std::streamsize>(n));
    }

    outSplats.resize(n);
    outPos3.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
        const RawSplatRecord& r = recs[i];
        GpuSplat& g = outSplats[i];
        g.px = r.pos[0]; g.py = r.pos[1]; g.pz = r.pos[2];
        outPos3[3*i] = g.px; outPos3[3*i+1] = g.py; outPos3[3*i+2] = g.pz;

        uint8_t cid = (labels.size() == n) ? labels[i] : 0;
        g.classBit = (1u << cid);

        g.r = r.rgba[0] / 255.0f;
        g.g = r.rgba[1] / 255.0f;
        g.b = r.rgba[2] / 255.0f;
        g.a = r.rgba[3] / 255.0f;

        float sx = r.scale[0], sy = r.scale[1], sz = r.scale[2];
        float qw = (r.rot[0] - 128.0f) / 128.0f;
        float qx = (r.rot[1] - 128.0f) / 128.0f;
        float qy = (r.rot[2] - 128.0f) / 128.0f;
        float qz = (r.rot[3] - 128.0f) / 128.0f;
        float ql = std::hypot(std::hypot(qw, qx), std::hypot(qy, qz));
        if (ql < 1e-8f) ql = 1.0f;
        float w = qw / ql, x = qx / ql, y = qy / ql, z = qz / ql;

        float R[9] = {
            1.0f - 2.0f*(y*y + z*z), 2.0f*(x*y - w*z),       2.0f*(x*z + w*y),
            2.0f*(x*y + w*z),       1.0f - 2.0f*(x*x + z*z), 2.0f*(y*z - w*x),
            2.0f*(x*z - w*y),       2.0f*(y*z + w*x),       1.0f - 2.0f*(x*x + y*y)
        };
        float M[9] = {
            R[0]*sx, R[1]*sy, R[2]*sz,
            R[3]*sx, R[4]*sy, R[5]*sz,
            R[6]*sx, R[7]*sy, R[8]*sz
        };
        g.c00 = M[0]*M[0] + M[1]*M[1] + M[2]*M[2];
        g.c01 = M[0]*M[3] + M[1]*M[4] + M[2]*M[5];
        g.c02 = M[0]*M[6] + M[1]*M[7] + M[2]*M[8];
        g.c11 = M[3]*M[3] + M[4]*M[4] + M[5]*M[5];
        g.c12 = M[3]*M[6] + M[4]*M[7] + M[5]*M[8];
        g.c22 = M[6]*M[6] + M[7]*M[7] + M[8]*M[8];
        g.pad0 = 0.0f;
        g.pad1 = 0.0f;
    }
    return true;
}

inline bool loadSceneMesh(const fs::path& outDir, std::vector<GpuMeshVertex>& outVerts, std::vector<uint32_t>& outIdx) {
    fs::path meshPly = outDir / "mesh.ply";
    std::error_code ec;
    if (!fs::is_regular_file(meshPly, ec)) return false;

    int nVerts = 0, nFaces = 0;
    std::vector<std::string> props, hdr;
    std::streamoff dataOff = 0;
    if (!parsePlyHeaderCounts(meshPly, nVerts, nFaces, props, hdr, dataOff) || nVerts <= 0 || nFaces <= 0) return false;

    auto fsize = fs::file_size(meshPly, ec);
    size_t bodyBytes = static_cast<size_t>(fsize - dataOff);
    std::vector<uint8_t> raw(bodyBytes);
    {
        std::ifstream f(meshPly, std::ios::binary);
        f.seekg(dataOff);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bodyBytes));
    }

    std::vector<uint8_t> labels;
    fs::path lblPath = outDir / "semantics" / "mesh_ply_labels.u8";
    if (fs::is_regular_file(lblPath, ec) && fs::file_size(lblPath, ec) == static_cast<uintmax_t>(nVerts)) {
        labels.resize(nVerts);
        std::ifstream lf(lblPath, std::ios::binary);
        lf.read(reinterpret_cast<char*>(labels.data()), nVerts);
    }

    outVerts.assign(nVerts, {});
    size_t o = 0;
    for (int i = 0; i < nVerts; ++i) {
        if (o + 15 > raw.size()) return false;
        std::memcpy(&outVerts[i].px, &raw[o], 12);
        outVerts[i].r = raw[o + 12];
        outVerts[i].g = raw[o + 13];
        outVerts[i].b = raw[o + 14];
        outVerts[i].cls = (labels.size() == static_cast<size_t>(nVerts)) ? labels[i] : 0;
        o += 15;
    }

    outIdx.resize(static_cast<size_t>(nFaces) * 3);
    for (int i = 0; i < nFaces; ++i) {
        if (o + 13 > raw.size()) return false;
        uint8_t cnt = raw[o++];
        uint32_t tri[3];
        std::memcpy(tri, &raw[o], 12);
        outIdx[3*i] = tri[0];
        outIdx[3*i+1] = tri[1];
        outIdx[3*i+2] = tri[2];
        o += static_cast<size_t>(cnt) * 4;
    }

    for (size_t i = 0; i < outIdx.size(); i += 3) {
        uint32_t ia = outIdx[i], ib = outIdx[i+1], ic = outIdx[i+2];
        if (ia >= outVerts.size() || ib >= outVerts.size() || ic >= outVerts.size()) continue;
        float ux = outVerts[ib].px - outVerts[ia].px;
        float uy = outVerts[ib].py - outVerts[ia].py;
        float uz = outVerts[ib].pz - outVerts[ia].pz;
        float vx = outVerts[ic].px - outVerts[ia].px;
        float vy = outVerts[ic].py - outVerts[ia].py;
        float vz = outVerts[ic].pz - outVerts[ia].pz;
        float nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
        outVerts[ia].nx += nx; outVerts[ia].ny += ny; outVerts[ia].nz += nz;
        outVerts[ib].nx += nx; outVerts[ib].ny += ny; outVerts[ib].nz += nz;
        outVerts[ic].nx += nx; outVerts[ic].ny += ny; outVerts[ic].nz += nz;
    }
    return true;
}

inline uint32_t parseHexColorABGR(const std::string& hex) {
    if (hex.size() < 7 || hex[0] != '#') return 0xFF80DE4Au;
    unsigned int r = 0, g = 0, b = 0;
    std::sscanf(hex.c_str() + 1, "%02x%02x%02x", &r, &g, &b);
    return 0xFF000000u | (b << 16) | (g << 8) | r;
}

inline bool loadSemanticsJson(const fs::path& outDir, std::vector<SemanticClass>& outClasses) {
    outClasses.clear();
    fs::path semP = outDir / "semantics" / "semantics.json";
    std::error_code ec;
    if (!fs::is_regular_file(semP, ec)) return false;

    std::ifstream f(semP);
    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t arrPos = txt.find("\"classes\"");
    if (arrPos == std::string::npos) return false;
    size_t p = txt.find('[', arrPos);
    if (p == std::string::npos) return false;

    auto extractStr = [&](const std::string& blk, const char* key) -> std::string {
        size_t k = blk.find(std::string("\"") + key + "\"");
        if (k == std::string::npos) return "";
        size_t q1 = blk.find('"', blk.find(':', k) + 1);
        if (q1 == std::string::npos) return "";
        size_t q2 = blk.find('"', q1 + 1);
        return (q2 != std::string::npos) ? blk.substr(q1 + 1, q2 - q1 - 1) : "";
    };
    auto extractInt = [&](const std::string& blk, const char* key) -> int {
        size_t k = blk.find(std::string("\"") + key + "\"");
        if (k == std::string::npos) return 0;
        size_t c = blk.find(':', k);
        return (c != std::string::npos) ? std::atoi(blk.c_str() + c + 1) : 0;
    };

    while (true) {
        size_t b1 = txt.find('{', p);
        if (b1 == std::string::npos) break;
        int depth = 1;
        size_t b2 = b1 + 1;
        while (b2 < txt.size() && depth > 0) {
            if (txt[b2] == '{') depth++;
            else if (txt[b2] == '}') depth--;
            b2++;
        }
        std::string blk = txt.substr(b1, b2 - b1);
        SemanticClass sc;
        sc.id = extractInt(blk, "id");
        sc.name = extractStr(blk, "name");
        sc.colorRgba = parseHexColorABGR(extractStr(blk, "color"));
        sc.numGaussians = extractInt(blk, "num_gaussians");
        size_t ck = blk.find("\"centroid\"");
        if (ck != std::string::npos) {
            size_t lb = blk.find('[', ck), rb = blk.find(']', ck);
            if (lb != std::string::npos && rb != std::string::npos) {
                std::string arr = blk.substr(lb + 1, rb - lb - 1);
                for (char& ch : arr) if (ch == ',') ch = ' ';
                std::istringstream iss(arr);
                iss >> sc.centroid[0] >> sc.centroid[1] >> sc.centroid[2];
            }
        }
        if (sc.id > 0 && !sc.name.empty()) outClasses.push_back(std::move(sc));
        p = b2;
    }
    return true;
}

// ============================================================================
// Pure C++ Exporters: Splat (.ply) & Mesh (.ply / glTF 2.0 .glb)
// ============================================================================

inline bool exportSplatPly(const fs::path& outDir, const std::set<int>& selectedIds, const fs::path& destPath, std::string& errOut) {
    fs::path scenePly = outDir / "scene.ply";
    std::error_code ec;
    if (!fs::is_regular_file(scenePly, ec)) {
        errOut = "scene.ply not found.";
        return false;
    }
    if (selectedIds.empty()) {
        fs::copy_file(scenePly, destPath, fs::copy_options::overwrite_existing, ec);
        if (ec) { errOut = ec.message(); return false; }
        return true;
    }

    int nTotal = 0, nFaces = 0;
    std::vector<std::string> props, hdr;
    std::streamoff dataOff = 0;
    if (!parsePlyHeaderCounts(scenePly, nTotal, nFaces, props, hdr, dataOff) || nTotal <= 0) {
        errOut = "Invalid scene.ply header.";
        return false;
    }
    int iOp = -1;
    for (size_t i = 0; i < props.size(); ++i) if (props[i] == "opacity") iOp = static_cast<int>(i);
    if (iOp < 0) { errOut = "Missing opacity property."; return false; }

    std::vector<uint8_t> labels(nTotal, 0);
    fs::path lblP = outDir / "semantics" / "scene_ply_labels.u8";
    if (fs::is_regular_file(lblP, ec) && fs::file_size(lblP, ec) == static_cast<uintmax_t>(nTotal)) {
        std::ifstream lf(lblP, std::ios::binary);
        lf.read(reinterpret_cast<char*>(labels.data()), nTotal);
    }

    size_t stride = props.size();
    std::vector<float> sdata(static_cast<size_t>(nTotal) * stride);
    {
        std::ifstream f(scenePly, std::ios::binary);
        f.seekg(dataOff);
        f.read(reinterpret_cast<char*>(sdata.data()), static_cast<std::streamsize>(sdata.size() * sizeof(float)));
    }

    std::vector<float> kept;
    kept.reserve(sdata.size() / 4);
    size_t keptCount = 0;
    for (int i = 0; i < nTotal; ++i) {
        if (selectedIds.find(static_cast<int>(labels[i])) == selectedIds.end()) continue;
        const float* row = &sdata[static_cast<size_t>(i) * stride];
        float op = 1.0f / (1.0f + std::exp(-std::clamp(row[iOp], -20.0f, 20.0f)));
        if (op < 0.05f) continue;
        kept.insert(kept.end(), row, row + stride);
        keptCount++;
    }

    std::ofstream out(destPath, std::ios::binary);
    if (!out) { errOut = "Cannot open output path for writing."; return false; }
    for (const auto& l : hdr) {
        if (l.rfind("element vertex ", 0) == 0) {
            std::string nl = "element vertex " + std::to_string(keptCount) + "\n";
            out.write(nl.data(), static_cast<std::streamsize>(nl.size()));
        } else {
            std::string nl = l + "\n";
            out.write(nl.data(), static_cast<std::streamsize>(nl.size()));
        }
    }
    if (!kept.empty()) {
        out.write(reinterpret_cast<const char*>(kept.data()), static_cast<std::streamsize>(kept.size() * sizeof(float)));
    }
    return true;
}

inline bool exportMeshFile(const fs::path& outDir, const std::set<int>& selectedIds, const fs::path& destPath, bool asGlb, std::string& errOut) {
    fs::path meshPly = outDir / "mesh.ply";
    std::error_code ec;
    if (!fs::is_regular_file(meshPly, ec)) {
        errOut = "mesh.ply not found.";
        return false;
    }
    if (!asGlb && selectedIds.empty()) {
        fs::copy_file(meshPly, destPath, fs::copy_options::overwrite_existing, ec);
        if (ec) { errOut = ec.message(); return false; }
        return true;
    }

    std::vector<GpuMeshVertex> verts;
    std::vector<uint32_t> idx;
    if (!loadSceneMesh(outDir, verts, idx)) {
        errOut = "Failed to load mesh.ply.";
        return false;
    }

    std::vector<GpuMeshVertex> outV;
    std::vector<uint32_t> outF;
    if (selectedIds.empty()) {
        outV = std::move(verts);
        outF = std::move(idx);
    } else {
        std::vector<int32_t> remap(verts.size(), -1);
        outF.reserve(idx.size() / 4);
        for (size_t i = 0; i < idx.size(); i += 3) {
            uint32_t a = idx[i], b = idx[i+1], c = idx[i+2];
            if (selectedIds.count(verts[a].cls) && selectedIds.count(verts[b].cls) && selectedIds.count(verts[c].cls)) {
                for (uint32_t vId : { a, b, c }) {
                    if (remap[vId] < 0) {
                        remap[vId] = static_cast<int32_t>(outV.size());
                        outV.push_back(verts[vId]);
                    }
                    outF.push_back(static_cast<uint32_t>(remap[vId]));
                }
            }
        }
    }

    if (!asGlb) {
        std::ofstream out(destPath, std::ios::binary);
        if (!out) { errOut = "Cannot write mesh .ply."; return false; }
        std::ostringstream hdr;
        hdr << "ply\nformat binary_little_endian 1.0\n"
            << "element vertex " << outV.size() << "\n"
            << "property float x\nproperty float y\nproperty float z\n"
            << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            << "element face " << (outF.size() / 3) << "\n"
            << "property list uchar int vertex_indices\nend_header\n";
        std::string hs = hdr.str();
        out.write(hs.data(), static_cast<std::streamsize>(hs.size()));
        for (const auto& v : outV) {
            out.write(reinterpret_cast<const char*>(&v.px), 12);
            out.write(reinterpret_cast<const char*>(&v.r), 3);
        }
        uint8_t three = 3;
        for (size_t i = 0; i < outF.size(); i += 3) {
            out.write(reinterpret_cast<const char*>(&three), 1);
            out.write(reinterpret_cast<const char*>(&outF[i]), 12);
        }
        return true;
    }

    // Write binary glTF 2.0 (.glb)
    if (outV.empty() || outF.empty()) {
        errOut = "Selected element contains no mesh triangles.";
        return false;
    }
    size_t nv = outV.size();
    std::vector<float> bPos(nv * 3), bNrm(nv * 3);
    std::vector<uint8_t> bCol(nv * 4);
    float minP[3] = { outV[0].px, outV[0].py, outV[0].pz };
    float maxP[3] = { outV[0].px, outV[0].py, outV[0].pz };

    for (size_t i = 0; i < nv; ++i) {
        const auto& v = outV[i];
        bPos[3*i] = v.px; bPos[3*i+1] = v.py; bPos[3*i+2] = v.pz;
        minP[0] = std::min(minP[0], v.px); minP[1] = std::min(minP[1], v.py); minP[2] = std::min(minP[2], v.pz);
        maxP[0] = std::max(maxP[0], v.px); maxP[1] = std::max(maxP[1], v.py); maxP[2] = std::max(maxP[2], v.pz);
        float nl = std::max(std::sqrt(v.nx*v.nx + v.ny*v.ny + v.nz*v.nz), 1e-12f);
        bNrm[3*i] = v.nx / nl; bNrm[3*i+1] = v.ny / nl; bNrm[3*i+2] = v.nz / nl;
        bCol[4*i] = v.r; bCol[4*i+1] = v.g; bCol[4*i+2] = v.b; bCol[4*i+3] = 255;
    }

    auto pad4 = [](size_t n) { return (n + 3u) & ~size_t(3u); };
    size_t szPos = bPos.size() * sizeof(float);
    size_t szNrm = bNrm.size() * sizeof(float);
    size_t szCol = bCol.size();
    size_t szIdx = outF.size() * sizeof(uint32_t);

    size_t offPos = 0;
    size_t offNrm = offPos + pad4(szPos);
    size_t offCol = offNrm + pad4(szNrm);
    size_t offIdx = offCol + pad4(szCol);
    size_t totalBin = offIdx + pad4(szIdx);

    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Asset Harvester\"},"
       << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],"
       << "\"materials\":[{\"pbrMetallicRoughness\":{\"metallicFactor\":0.0,\"roughnessFactor\":0.9},\"doubleSided\":true}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},\"indices\":3,\"material\":0,\"mode\":4}]}],"
       << "\"buffers\":[{\"byteLength\":" << totalBin << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << offPos << ",\"byteLength\":" << szPos << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << offNrm << ",\"byteLength\":" << szNrm << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << offCol << ",\"byteLength\":" << szCol << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << offIdx << ",\"byteLength\":" << szIdx << ",\"target\":34963}],"
       << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\","
       << "\"min\":[" << minP[0] << "," << minP[1] << "," << minP[2] << "],"
       << "\"max\":[" << maxP[0] << "," << maxP[1] << "," << maxP[2] << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5121,\"normalized\":true,\"count\":" << nv << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":3,\"componentType\":5125,\"count\":" << outF.size() << ",\"type\":\"SCALAR\"}]}";

    std::string jsonStr = js.str();
    while ((jsonStr.size() % 4) != 0) jsonStr.push_back(' ');

    std::vector<uint8_t> binBlob(totalBin, 0);
    std::memcpy(binBlob.data() + offPos, bPos.data(), szPos);
    std::memcpy(binBlob.data() + offNrm, bNrm.data(), szNrm);
    std::memcpy(binBlob.data() + offCol, bCol.data(), szCol);
    std::memcpy(binBlob.data() + offIdx, outF.data(), szIdx);

    std::ofstream out(destPath, std::ios::binary);
    if (!out) { errOut = "Cannot write mesh .glb."; return false; }
    uint32_t magic = 0x46546C67u, version = 2u;
    uint32_t totalLen = static_cast<uint32_t>(12 + 8 + jsonStr.size() + 8 + binBlob.size());
    uint32_t jsonLen = static_cast<uint32_t>(jsonStr.size()), jsonType = 0x4E4F534Au;
    uint32_t binLen = static_cast<uint32_t>(binBlob.size()), binType = 0x004E4942u;

    out.write(reinterpret_cast<const char*>(&magic), 4);
    out.write(reinterpret_cast<const char*>(&version), 4);
    out.write(reinterpret_cast<const char*>(&totalLen), 4);
    out.write(reinterpret_cast<const char*>(&jsonLen), 4);
    out.write(reinterpret_cast<const char*>(&jsonType), 4);
    out.write(jsonStr.data(), static_cast<std::streamsize>(jsonStr.size()));
    out.write(reinterpret_cast<const char*>(&binLen), 4);
    out.write(reinterpret_cast<const char*>(&binType), 4);
    out.write(reinterpret_cast<const char*>(binBlob.data()), static_cast<std::streamsize>(binBlob.size()));
    return true;
}
