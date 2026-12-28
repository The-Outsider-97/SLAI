@echo off
rem Builds everything: the Windows installers of CADCon, Documaster, Reader and SciCal, and the Android apps of the last three.
rem   build-all.cmd              everything
rem   build-all.cmd windows      only the installers
rem   build-all.cmd android      only the Android apps
rem One that fails does not stop the others; the list at the end says how each went. Results are gathered in applications\_packages.
setlocal EnableExtensions
set "SLAI_NO_PAUSE=1"
set "HERE=%~dp0"
for %%i in ("%~dp0..\..") do set "APPS=%%~fi"
set "OUT=%APPS%\_packages"
set "WHAT=%~1"
if not exist "%OUT%" mkdir "%OUT%"
del /q "%OUT%\summary.txt" 2>nul
title Building SLAI apps - one window is enough

if /i not "%WHAT%"=="android" for %%a in (CADCon Documaster Reader SciCal) do (
  echo Building %%a for Windows. The details are in "%OUT%\%%a-windows.log" ...
  call "%HERE%windows.cmd" "%APPS%\%%a" >"%OUT%\%%a-windows.log" 2>&1
  if errorlevel 1 (echo FAILED  %%a for Windows>>"%OUT%\summary.txt") else (
    copy /y "%APPS%\%%a\src-tauri\target\release\bundle\nsis\*.exe" "%OUT%\" >nul
    echo OK      %%a for Windows>>"%OUT%\summary.txt"
  )
)
if /i not "%WHAT%"=="windows" for %%a in (Documaster Reader SciCal) do (
  echo Building %%a for Android. The details are in "%OUT%\%%a-android.log" ...
  call "%HERE%android.cmd" "%APPS%\%%a" >"%OUT%\%%a-android.log" 2>&1
  if errorlevel 1 (echo FAILED  %%a for Android>>"%OUT%\summary.txt") else (
    copy /b /y "%APPS%\%%a\src-tauri\gen\android\app\build\outputs\apk\universal\debug\*.apk" "%OUT%\SLAI %%a.apk" >nul
    echo OK      %%a for Android>>"%OUT%\summary.txt"
  )
)
echo.
type "%OUT%\summary.txt"
echo.
echo The finished files are in %OUT%
start "" "%OUT%"
pause
