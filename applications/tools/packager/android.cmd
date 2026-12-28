@echo off
rem Builds the Android app (.apk) of one SLAI application: android.cmd FOLDER. The applications' build-android.cmd files call this.
rem Needs: Android Studio (https://developer.android.com/studio) with its SDK and NDK, Node.js, Python 3.13 and Rust.
rem In Android Studio: Settings > Languages & Frameworks > Android SDK > SDK Tools > tick "NDK (Side by side)" and
rem "Android SDK Command-line Tools", then Apply. In Windows: turn on Developer Mode (Tauri's Android build makes symbolic links).
rem Set SLAI_NO_PAUSE=1 to run without waiting for a key at the end.
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~1" || exit /b 1
for %%i in ("%CD%") do set "NAME=%%~nxi"
echo.
echo === %NAME%: building the Android app ===
echo.

rem --- find Java (the one that comes with Android Studio)
if not defined JAVA_HOME (
  if exist "%ProgramFiles%\Android\Android Studio\jbr\bin\java.exe" set "JAVA_HOME=%ProgramFiles%\Android\Android Studio\jbr"
)
if not defined JAVA_HOME (
  echo Android Studio was not found in "%ProgramFiles%\Android\Android Studio".
  echo Install it from https://developer.android.com/studio , open it once so it downloads the Android SDK, then run this file again.
  echo If it is installed somewhere else, set JAVA_HOME to its "jbr" folder first.
  goto :fail
)
set "PATH=%JAVA_HOME%\bin;%PATH%"

rem --- find the Android SDK and NDK
if not defined ANDROID_HOME set "ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk"
if not exist "%ANDROID_HOME%\platforms" (
  echo The Android SDK was not found in "%ANDROID_HOME%". Open Android Studio once so it installs it, or set ANDROID_HOME.
  goto :fail
)
if not defined NDK_HOME (
  if exist "%ANDROID_HOME%\ndk" (
    for /f "delims=" %%i in ('dir /b /ad /o-n "%ANDROID_HOME%\ndk"') do if not defined NDK_HOME set "NDK_HOME=%ANDROID_HOME%\ndk\%%i"
  )
)
if not defined NDK_HOME (
  echo The Android NDK was not found. In Android Studio: Settings ^> Languages ^& Frameworks ^> Android SDK ^> SDK Tools,
  echo tick "NDK (Side by side)", press Apply, then run this file again.
  goto :fail
)
echo Java : %JAVA_HOME%
echo SDK  : %ANDROID_HOME%
echo NDK  : %NDK_HOME%
echo.

call rustup target add aarch64-linux-android || goto :fail
call npm.cmd install --no-audit --no-fund || goto :fail
call npm.cmd run build || goto :fail
call npm.cmd run splash || goto :fail

rem --- a Python 3.13 environment with only the phone's packages: Android's Python is 3.13, and the build needs the same version
if not exist ".venv-android\Scripts\python.exe" (
  py -3.13 -m venv .venv-android 2>nul || python -m venv .venv-android || goto :fail
)
set "PY=.venv-android\Scripts\python.exe"
"%PY%" -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 13))"
if errorlevel 1 (
  echo Python 3.13 is needed for the Android app. Install it from https://www.python.org/downloads/ ,
  echo delete the .venv-android folder here and run this file again.
  goto :fail
)
"%PY%" -m pip install --quiet --disable-pip-version-check -r packaging\requirements-android.txt || goto :fail
rem which SLAI files does it use with only the phone's packages? Then use every feature from the files the phone will get.
"%PY%" ..\tools\package_app.py trace --phone || goto :fail
"%PY%" ..\tools\package_app.py smoke --phone || goto :fail

if not exist "src-tauri\gen\android\app\build.gradle.kts" (
  call npm.cmd run tauri -- android init || goto :fail
)
"%PY%" ..\tools\package_app.py android || goto :fail
if exist "src-tauri\gen\android\app\build\outputs\apk" rmdir /s /q "src-tauri\gen\android\app\build\outputs\apk"
call npm.cmd run tauri -- android build --apk --debug --target aarch64 || goto :fail

echo.
echo === %NAME%: done. The .apk is in src-tauri\gen\android\app\build\outputs\apk\universal\debug ===
echo Copy it to your phone and open it (allow "install unknown apps" when asked).
if not defined SLAI_NO_PAUSE (start "" "src-tauri\gen\android\app\build\outputs\apk" & pause)
exit /b 0

:fail
echo.
echo === %NAME%: the build stopped. Read the last lines above. ===
echo (If they mention symbolic links: turn on Developer Mode in Windows settings and run this file again.)
if not defined SLAI_NO_PAUSE pause
exit /b 1
