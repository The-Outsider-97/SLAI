@echo off
rem Builds the SLAI Shadow Sovereignty installer for Windows. Double-click this file, or run it from a terminal.
rem It needs Node.js, Python 3.10+ and Rust (with the Visual Studio C++ Build Tools). The first run takes several minutes.
rem The installed program runs the atlas inside THIS SLAI checkout's Python environment (its "venv" folder), so the real SLAI Spatial Agent is used.
rem Keep the checkout where it is, or rebuild after moving it (or set the SLAI_ROOT environment variable to the SLAI folder).
setlocal
cd /d "%~dp0"
echo.
echo === SLAI Shadow Sovereignty: building the Windows installer ===
echo.

if not exist "..\..\venv\Scripts\python.exe" (
  echo SLAI's Python environment was not found: ..\..\venv\Scripts\python.exe
  echo Create it first, from the SLAI folder: python -m venv venv ^&^& venv\Scripts\python -m pip install -r requirements.txt
  goto :fail
)
call npm.cmd install || goto :fail
call npm.cmd run build || goto :fail
rem the native window's start-up page uses the shared start-up screen's stylesheet
call npm.cmd run splash || goto :fail

rem The installed program is only useful if the atlas can start here, so ask it first (it says what is missing, for example the Spatial Agent).
pushd "..\.."
"venv\Scripts\python.exe" -m applications.shadow_sovereignty --check || (popd & echo The check above says what is missing. & goto :fail)
popd

if not exist ".venv-engine\Scripts\python.exe" (
  python -m venv .venv-engine || goto :fail
)
".venv-engine\Scripts\python.exe" -m pip install --quiet pyinstaller || goto :fail
".venv-engine\Scripts\python.exe" ..\tools\build\freeze_launcher.py --app . || goto :fail

call npm.cmd run tauri -- build || goto :fail

echo.
echo === Done. The installer is in src-tauri\target\release\bundle\nsis ===
start "" "src-tauri\target\release\bundle\nsis"
pause
exit /b 0

:fail
echo.
echo === The build stopped. Read the last lines above; if you send them to me I will fix it. ===
pause
exit /b 1
