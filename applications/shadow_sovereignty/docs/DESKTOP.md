# Shadow Sovereignty as a desktop program

The installed program is the same atlas in its own window, built like SciCal's (a Tauri 2 shell around the local server). Nothing about the atlas changes: the
window shows the page the server serves at `127.0.0.1`, and the real SLAI Spatial Agent does the spatial reasoning. **There is no stand-alone mode.**

## How it fits together

```
window (Tauri, src-tauri/)  ──starts──►  launcher (frozen, applications/tools/desktop.py)  ──starts──►  python -m applications.shadow_sovereignty
   shows splash.html                       finds the SLAI checkout (slai_root.txt / SLAI_ROOT)           in the checkout's own venv, so the agents are SLAI's
   waits for one line  ◄───── SHADOW_SOVEREIGNTY_READY {"port","token","url","version"} ◄───────────────  --ready-line --port-fallback --exit-on-stdin-close
   then opens the url   ◄───── SHADOW_SOVEREIGNTY_ERROR <what is wrong>   (and the window shows it)
```

* The **launcher** is the same for every SLAI application (`applications/tools/desktop.py`); an application only describes itself in `desktop.json`.
  When SLAI's environment cannot be used it says exactly what is missing and stops. The engine's own messages go to `%LOCALAPPDATA%\SLAI\Shadow Sovereignty\engine.log`.
* The **server options** are shared too (`applications/tools/server/launch.py`): `--ready-line`, `--port-fallback` (the window prefers port 47871 so its
  browser storage stays the same; any free port is used when that one is taken) and `--exit-on-stdin-close` (the engine ends with the window; it watches
  processes, not standard input, because a blocked read of a pipe hangs the child processes the agents start on Windows).
* The program only runs while the SLAI checkout it was built from is there. Move the checkout and rebuild, or set the `SLAI_ROOT` environment variable.
* Desktop only. SciCal also has Android and iOS builds; the atlas does not.

## The start-up screens

Both start-up screens are the shared one that SPADRA and SLAI Writer show (`applications/tools/web/startup`), with the Shadow Sovereignty logo: the rotating rings
round the logo, the status line, the progress bar, the name and *The Planetary Atlas*.

1. The **window's own page** (`src-tauri/splash`) shows it while the engine starts. Its stylesheet is the shared one, copied there by `npm run splash`.
2. The **atlas page** then shows it again with the layout SLAI Writer uses (`data-variant="branded"`): the status line follows the real stages (connecting to the
   Spatial Agent, loading the world piece by piece, preparing the atlas, loading the map pictures), the bar fills as they complete, and the screen fades out when
   the atlas has its pictures (after 30 seconds at most). A failure shows its reason and offers Reload.

## Build the Windows installer

Needs Node.js, Python 3.10+, Rust with the Visual Studio C++ Build Tools, and SLAI's own `venv` in the SLAI folder.

```powershell
applications\shadow_sovereignty\build-windows.cmd      # or: npm run app:build:windows inside applications\shadow_sovereignty
```

It builds the web client, checks that the atlas can start here (`--check`), freezes the launcher (`..\tools\build\freeze_launcher.py --app .`, into `src-tauri\engine`)
and runs `tauri build`. The installer is in `src-tauri\target\release\bundle\nsis`.

Try the pieces without Tauri:

```powershell
python ..\tools\build\freeze_launcher.py --app . --out C:\temp\ss-engine
C:\temp\ss-engine\shadow-sovereignty-engine.exe --no-browser --port-fallback --ready-line
npm run app:dev            # a window around the checkout's own Python (needs Rust; SHADOW_SOVEREIGNTY_DEV_PYTHON picks the Python)
```

## What is tested where

* Python (no Rust needed): the protocol lines, the launcher's errors, the port fallback and the options (`applications/tools/tests/test_desktop.py`); that
  `desktop.json`, the Rust constants, the Tauri configuration, versions and icons agree, and that a failed start is exactly one `…_ERROR` line
  (`tests/test_desktop_config.py`).
* Not tested in this repository's automated tests: compiling the Rust shell, PyInstaller, the installer and the window itself. Those run on your Windows machine.
