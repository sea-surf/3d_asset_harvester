#pragma once

#include "scene_io.h"
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <regex>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <shobjidl.h>
#endif

// ============================================================================
// Native OS File & Folder Dialogs (Win32)
// ============================================================================

inline std::vector<fs::path> openMediaFilesDialog(HWND owner = nullptr) {
    std::vector<fs::path> result;
#ifdef _WIN32
    std::vector<wchar_t> fileBuf(32768, 0);
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFilter = L"Images & Videos (*.jpg;*.jpeg;*.png;*.mp4;*.mov;*.srt)\0*.jpg;*.jpeg;*.png;*.mp4;*.mov;*.srt;*.mrk\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = fileBuf.data();
    ofn.nMaxFile = static_cast<DWORD>(fileBuf.size());
    ofn.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_ALLOWMULTISELECT | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) {
        const wchar_t* p = fileBuf.data();
        fs::path first(p);
        p += wcslen(p) + 1;
        if (*p == L'\0') {
            result.push_back(first);
        } else {
            while (*p) {
                result.push_back(first / p);
                p += wcslen(p) + 1;
            }
        }
    }
#endif
    return result;
}

inline fs::path openFolderDialog(HWND owner = nullptr) {
    fs::path chosen;
#ifdef _WIN32
    HRESULT hrCo = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dlg)))) {
        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR);
        if (SUCCEEDED(dlg->Show(owner))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item))) {
                PWSTR pszPath = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &pszPath))) {
                    chosen = fs::path(pszPath);
                    CoTaskMemFree(pszPath);
                }
                item->Release();
            }
        }
        dlg->Release();
    }
    if (SUCCEEDED(hrCo)) CoUninitialize();
#endif
    return chosen;
}

inline fs::path saveAssetDialog(const std::string& defaultName, const wchar_t* filter, const wchar_t* defExt, HWND owner = nullptr) {
    fs::path chosen;
#ifdef _WIN32
    wchar_t fileBuf[MAX_PATH] = {};
    std::wstring wDef(defaultName.begin(), defaultName.end());
    wcsncpy_s(fileBuf, wDef.c_str(), _TRUNCATE);

    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = defExt;
    ofn.Flags = OFN_EXPLORER | OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetSaveFileNameW(&ofn)) {
        chosen = fs::path(fileBuf);
    }
#endif
    return chosen;
}

// ============================================================================
// Silent Subprocess Runner (CREATE_NO_WINDOW + Live Line Streaming)
// ============================================================================

template <typename LineFn>
inline int runProcessSilent(const std::wstring& cmdLine, const fs::path& workDir, LineFn onLine) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa = { sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE };
    HANDLE hRead = nullptr, hWrite = nullptr;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0)) return -1;
    SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = hWrite;
    si.hStdError = hWrite;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi = {};
    std::vector<wchar_t> mutableCmd(cmdLine.begin(), cmdLine.end());
    mutableCmd.push_back(L'\0');
    std::wstring wDir = workDir.wstring();

    BOOL ok = CreateProcessW(
        nullptr, mutableCmd.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW, nullptr, wDir.empty() ? nullptr : wDir.c_str(), &si, &pi
    );
    CloseHandle(hWrite);
    if (!ok) {
        CloseHandle(hRead);
        return -1;
    }

    std::string carry;
    char buf[512];
    DWORD nRead = 0;
    while (ReadFile(hRead, buf, sizeof(buf), &nRead, nullptr) && nRead > 0) {
        carry.append(buf, nRead);
        size_t nl;
        while ((nl = carry.find('\n')) != std::string::npos) {
            std::string line = carry.substr(0, nl);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) onLine(line);
            carry.erase(0, nl + 1);
        }
    }
    if (!carry.empty()) onLine(carry);

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exitCode = 0;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(hRead);
    return static_cast<int>(exitCode);
#else
    return -1;
#endif
}

inline std::wstring findOnPathOrCandidates(const std::wstring& exeName, const std::vector<fs::path>& extra = {}) {
    std::error_code ec;
    for (const auto& p : extra) {
        if (fs::is_regular_file(p, ec)) return p.wstring();
    }
#ifdef _WIN32
    wchar_t found[MAX_PATH] = {};
    if (SearchPathW(nullptr, exeName.c_str(), nullptr, MAX_PATH, found, nullptr) > 0) {
        return std::wstring(found);
    }
#endif
    return L"";
}

// ============================================================================
// Background Pipeline & YOLO Thread Manager
// ============================================================================

class PipelineRunner {
public:
    std::atomic<bool> jobActive{ false };
    std::atomic<float> jobProgress{ 0.0f };
    std::atomic<bool> jobJustFinished{ false };

    std::atomic<bool> yoloActive{ false };
    std::atomic<bool> yoloJustFinished{ false };

    mutable std::mutex mtx;
    std::string stageText;
    std::string lastLogLine;
    std::string jobError;
    std::string finishedRunId;
    std::string yoloStatusText;

    ~PipelineRunner() {
        if (jobThread_.joinable()) jobThread_.join();
        if (yoloThread_.joinable()) yoloThread_.join();
    }

    void setStatus(const std::string& stage, float pct, const std::string& log = "") {
        std::lock_guard<std::mutex> lk(mtx);
        stageText = stage;
        jobProgress = pct;
        if (!log.empty()) lastLogLine = log;
    }

    static bool runYoloSubprocess(const fs::path& rootDir, const fs::path& outDir, const std::string& customPrompt, float mpu, std::string& errMsg) {
        std::error_code ec;
        fs::path semScript = rootDir / "app" / "semantics.py";
        if (!fs::is_regular_file(semScript, ec)) {
            errMsg = "app/semantics.py not found in workspace.";
            return false;
        }

        fs::path reqFile = outDir / "semantics_req.tmp.json";
        fs::path outFile = outDir / "semantics_req.tmp.out.json";
        {
            std::ofstream rf(reqFile);
            std::string escapedDir = outDir.string();
            for (size_t i = 0; i < escapedDir.size(); ++i) {
                if (escapedDir[i] == '\\') { escapedDir.insert(i, "\\"); ++i; }
            }
            rf << "{\n"
               << "  \"out_dir\": \"" << escapedDir << "\",\n"
               << "  \"custom_prompt\": \"" << customPrompt << "\",\n"
               << "  \"num_frames\": 10,\n"
               << "  \"meters_per_unit\": " << mpu << "\n"
               << "}\n";
        }

        std::wstring cmd;
        fs::path venvPy = rootDir / ".venv" / "Scripts" / "python.exe";
        std::wstring uvBin = findOnPathOrCandidates(L"uv.exe", {
            fs::path(_wgetenv(L"USERPROFILE") ? _wgetenv(L"USERPROFILE") : L"") / ".local" / "bin" / "uv.exe"
        });

        if (fs::is_regular_file(venvPy, ec)) {
            cmd = L"\"" + venvPy.wstring() + L"\" \"" + semScript.wstring() + L"\" \"" + reqFile.wstring() + L"\"";
        } else if (!uvBin.empty()) {
            cmd = L"\"" + uvBin + L"\" run --with numpy --with scipy --with opencv-python --with ultralytics "
                  L"--with \"clip @ git+https://github.com/ultralytics/CLIP.git\" python \"" +
                  semScript.wstring() + L"\" \"" + reqFile.wstring() + L"\"";
        } else {
            cmd = L"python \"" + semScript.wstring() + L"\" \"" + reqFile.wstring() + L"\"";
        }

        std::string lastErr;
        int rc = runProcessSilent(cmd, rootDir, [&](const std::string& l) { lastErr = l; });
        fs::remove(reqFile, ec);
        fs::remove(outFile, ec);
        if (rc != 0) {
            errMsg = lastErr.empty() ? "YOLO subprocess exited with error." : lastErr;
            return false;
        }
        return true;
    }

    void startYoloScan(const fs::path& rootDir, const fs::path& outDir, const std::string& customPrompt, float mpu) {
        if (yoloActive.load()) return;
        if (yoloThread_.joinable()) yoloThread_.join();
        yoloActive = true;
        {
            std::lock_guard<std::mutex> lk(mtx);
            yoloStatusText = "Analyzing dataset with YOLO...";
        }
        yoloThread_ = std::thread([this, rootDir, outDir, customPrompt, mpu]() {
            std::string err;
            bool ok = runYoloSubprocess(rootDir, outDir, customPrompt, mpu, err);
            {
                std::lock_guard<std::mutex> lk(mtx);
                yoloStatusText = ok ? "" : ("Analysis unavailable: " + err);
            }
            if (ok) yoloJustFinished = true;
            yoloActive = false;
        });
    }

    void startDatasetJob(const fs::path& rootDir, std::string runId, std::vector<fs::path> files, fs::path folderPath) {
        if (jobActive.load()) return;
        if (jobThread_.joinable()) jobThread_.join();

        for (char& c : runId) {
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') c = '_';
        }
        if (runId.empty()) runId = "scene";

        jobActive = true;
        {
            std::lock_guard<std::mutex> lk(mtx);
            jobError.clear();
            stageText = "Preparing dataset...";
            lastLogLine.clear();
            jobProgress = 0.05f;
        }

        jobThread_ = std::thread([this, rootDir, runId, files = std::move(files), folderPath]() {
            std::error_code ec;
            try {
                fs::path runRoot = rootDir / "runs" / runId;
                fs::path inImages = runRoot / "input_images";
                fs::path outDir = runRoot / "output";
                fs::create_directories(inImages, ec);
                for (const auto& old : fs::directory_iterator(inImages, ec)) {
                    if (old.is_regular_file(ec)) fs::remove(old.path(), ec);
                }

                std::vector<fs::path> inputs = files;
                if (inputs.empty() && !folderPath.empty()) {
                    fs::path src = folderPath.is_absolute() ? folderPath : (rootDir / folderPath);
                    if (!fs::is_directory(src, ec)) throw std::runtime_error("Folder not found: " + src.string());
                    for (const auto& ent : fs::directory_iterator(src, ec)) {
                        if (ent.is_regular_file(ec)) inputs.push_back(ent.path());
                    }
                }
                std::sort(inputs.begin(), inputs.end());

                std::wstring ffmpeg = findOnPathOrCandidates(L"ffmpeg.exe", { L"C:\\ffmpeg\\ffmpeg.exe" });
                int pIdx = 0, vIdx = 0;
                for (const auto& p : inputs) {
                    std::string ext = p.extension().string();
                    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                    std::string stemUp = p.stem().string();
                    std::transform(stemUp.begin(), stemUp.end(), stemUp.begin(), ::toupper);
                    if (stemUp.size() >= 2 && stemUp.substr(stemUp.size() - 2) == "_F") continue;

                    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
                        char nameBuf[64];
                        std::snprintf(nameBuf, sizeof(nameBuf), "photo_%04d%s", pIdx++, ext.c_str());
                        fs::copy_file(p, inImages / nameBuf, fs::copy_options::overwrite_existing, ec);
                    } else if (ext == ".mp4" || ext == ".mov" || ext == ".avi" || ext == ".mkv") {
                        if (ffmpeg.empty()) throw std::runtime_error("FFmpeg is required on PATH to extract video frames.");
                        setStatus("Extracting media frames...", 0.10f, "Extracting " + p.filename().string());
                        char patBuf[64];
                        std::snprintf(patBuf, sizeof(patBuf), "v%02d_%%06d.jpg", vIdx++);
                        fs::path outPat = inImages / patBuf;
                        std::wstring cmd = L"\"" + ffmpeg + L"\" -y -hide_banner -loglevel error -i \"" +
                            p.wstring() + L"\" -vf \"select='not(mod(n\\,10))'\" -fps_mode passthrough -frame_pts 1 -q:v 2 \"" +
                            outPat.wstring() + L"\"";
                        if (runProcessSilent(cmd, rootDir, [](const std::string&) {}) != 0) {
                            throw std::runtime_error("FFmpeg frame extraction failed.");
                        }
                    }
                }

                int nFrames = 0;
                for (const auto& f : fs::directory_iterator(inImages, ec)) if (f.is_regular_file(ec)) nFrames++;
                if (nFrames < 3) throw std::runtime_error("Need at least 3 valid images or video frames.");

                // Locate or auto-download gsplat_photos.exe
                fs::path binDir = rootDir / "bin";
                fs::create_directories(binDir, ec);
                std::wstring gsplat = findOnPathOrCandidates(L"gsplat_photos.exe", {
                    binDir / "gsplat_photos.exe",
                    getExecutableDir() / "bin" / "gsplat_photos.exe",
                    getExecutableDir() / "gsplat_photos.exe",
                    rootDir / "target" / "release" / "examples" / "gsplat_photos.exe"
                });

                if (gsplat.empty()) {
                    setStatus("Downloading reconstruction engine...", 0.14f, "Fetching visloc-rs prebuilt engine...");
                    fs::path zipP = binDir / "visloc-rs.zip";
                    std::wstring dlCmd = L"curl.exe -L -s -o \"" + zipP.wstring() +
                        L"\" \"https://github.com/rsasaki0109/visloc-rs/releases/download/v0.6.0/visloc-rs-v0.6.0-x86_64-pc-windows-msvc.zip\"";
                    runProcessSilent(dlCmd, binDir, [](const std::string&) {});
                    std::wstring uzCmd = L"tar.exe -xf \"" + zipP.wstring() + L"\" -C \"" + binDir.wstring() + L"\"";
                    runProcessSilent(uzCmd, binDir, [](const std::string&) {});
                    fs::remove(zipP, ec);
                    gsplat = findOnPathOrCandidates(L"gsplat_photos.exe", { binDir / "gsplat_photos.exe" });
                    if (gsplat.empty()) throw std::runtime_error("Could not find or download gsplat_photos.exe in bin/.");
                }

                fs::remove_all(outDir, ec);
                bool hasCuda = !findOnPathOrCandidates(L"nvidia-smi.exe", { L"C:\\Windows\\System32\\nvidia-smi.exe" }).empty();
                int steps = hasCuda ? 20000 : 10000;
                int maxSize = hasCuda ? 1600 : 1024;
                int maxKp = hasCuda ? 8192 : 4096;

                setStatus("Aligning camera poses...", 0.18f, "Running Structure-from-Motion...");
                std::wstring cmd = L"\"" + gsplat + L"\" --images \"" + inImages.wstring() +
                    L"\" --out \"" + outDir.wstring() +
                    L"\" --max-size " + std::to_wstring(maxSize) +
                    L" --max-keypoints " + std::to_wstring(maxKp) +
                    L" --exhaustive-max 0 --window 12 --retrieval 8 --stream-images --steps " +
                    std::to_wstring(steps) + L" --normal-weight 0.005 --appearance";

                int rc = runProcessSilent(cmd, rootDir, [&](const std::string& s) {
                    if (s.rfind("sfm done", 0) == 0) {
                        setStatus("Training 3D Gaussian Splat...", 0.30f, s);
                    } else if (s.rfind("step ", 0) == 0) {
                        int cur = std::atoi(s.c_str() + 5);
                        float p = std::min(0.88f, 0.30f + 0.58f * (static_cast<float>(cur) / static_cast<float>(steps)));
                        setStatus("Training 3D Gaussian Splat...", p, s);
                    } else if (s.rfind("mesh:", 0) == 0) {
                        setStatus("Generating 3D Surface Mesh...", 0.91f, s);
                    } else if (s.rfind("TIMING ", 0) != 0 && s.rfind("BA_", 0) != 0 && s.rfind("REGISTER ", 0) != 0) {
                        std::lock_guard<std::mutex> lk(mtx);
                        lastLogLine = s;
                    }
                });
                if (rc != 0) throw std::runtime_error("Reconstruction engine exited with code " + std::to_string(rc));

                buildSplatCacheFromPly(outDir / "scene.ply", outDir / "cache_full.splat");

                setStatus("Isolating elements with YOLO...", 0.95f, "Running YOLO on sampled dataset frames...");
                SceneCameras cams = readColmapCameras(outDir);
                std::string yErr;
                runYoloSubprocess(rootDir, outDir, "", cams.mpu, yErr);

                {
                    std::lock_guard<std::mutex> lk(mtx);
                    stageText = "Complete";
                    jobProgress = 1.0f;
                    finishedRunId = runId;
                }
                jobJustFinished = true;
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lk(mtx);
                jobError = ex.what();
                stageText = std::string("Error: ") + ex.what();
            }
            jobActive = false;
        });
    }

private:
    std::thread jobThread_;
    std::thread yoloThread_;
};
