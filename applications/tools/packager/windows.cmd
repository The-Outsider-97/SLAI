@echo off
rem Builds the Windows installer of one SLAI application: windows.cmd FOLDER. The applications' build-windows.cmd files call this.
rem Needs Node.js, Python 3.12 or 3.13, Rust with the Visual Studio C++ Build Tools, and internet access for npm, pip and cargo.
rem Set SLAI_NO_PAUSE=1 to run without waiting for a key at the end.
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~1" || exit /b 1
for %%i in ("%CD%") do set "NAME=%%~nxi"
echo.
echo === %NAME%: building the Windows installer ===
echo.
where node >nul 2>nul || (echo Node.js was not found. Install it from https://nodejs.org & goto :fail)
where cargo >nul 2>nul || (echo Rust was not found. Install it from https://rustup.rs & goto :fail)

echo [1/5] Web page
call npm.cmd install --no-audit --no-fund || goto :fail
call npm.cmd run build || goto :fail
call npm.cmd run splash || goto :fail

echo [2/5] Python environment with only this application's packages
if not exist ".venv-windows\Scripts\python.exe" (
  py -3.13 -m venv .venv-windows 2>nul || py -3.12 -m venv .venv-windows 2>nul || python -m venv .venv-windows || goto :fail
)
set "PY=.venv-windows\Scripts\python.exe"
"%PY%" -m pip install --quiet --disable-pip-version-check -r packaging\requirements-windows.txt pyinstaller || goto :fail

echo [3/5] Which SLAI files does it use? (runs the application's features)
"%PY%" ..\tools\package_app.py trace || goto :fail

echo [4/5] Package those files, and use the result
"%PY%" ..\tools\package_app.py build || goto :fail
"%PY%" ..\tools\package_app.py smoke || goto :fail

echo [5/5] Installer
rem installers of earlier builds are not removed by Tauri; without this an old one could be mistaken for the new one
if exist "src-tauri\target\release\bundle" rmdir /s /q "src-tauri\target\release\bundle"
if exist "src-tauri\target\release\engine" rmdir /s /q "src-tauri\target\release\engine"
call npm.cmd run tauri -- build || goto :fail

echo.
echo === %NAME%: done. The installer is in src-tauri\target\release\bundle\nsis ===
if not defined SLAI_NO_PAUSE (start "" "src-tauri\target\release\bundle\nsis" & pause)
exit /b 0

:fail
echo.
echo === %NAME%: the build stopped. Read the last lines above. ===
if not defined SLAI_NO_PAUSE pause
exit /b 1
