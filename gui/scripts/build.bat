@echo off
setlocal
cd /d "%~dp0.."
set BUILD_DIR=build
set DIST_DIR=dist

if "%~1"=="clean" (
    echo [AssetHarvester] Cleaning old build files...
    if exist %BUILD_DIR% rd /s /q %BUILD_DIR%
    if exist %DIST_DIR% rd /s /q %DIST_DIR%
)

if not exist %BUILD_DIR% mkdir %BUILD_DIR%
if not exist %DIST_DIR% mkdir %DIST_DIR%

cd %BUILD_DIR%
echo [AssetHarvester] Configuring CMake project...
cmake ..
if %ERRORLEVEL% NEQ 0 (
    echo [AssetHarvester] CMake configuration failed!
    exit /b %ERRORLEVEL%
)

echo [AssetHarvester] Building standalone Release executable...
cmake --build . --config Release --parallel
if %ERRORLEVEL% NEQ 0 (
    echo [AssetHarvester] Build failed!
    exit /b %ERRORLEVEL%
)

cd ..
copy /Y "%BUILD_DIR%\Release\AssetHarvester.exe" "%DIST_DIR%\AssetHarvester.exe" >nul
echo.
echo [AssetHarvester] Build successful!
echo Standalone executable ready for download at: %CD%\%DIST_DIR%\AssetHarvester.exe
