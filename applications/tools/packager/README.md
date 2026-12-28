# The packager

Makes a Windows installer or an Android app of one SLAI application, carrying **only the parts of SLAI that application really uses**. CADCon, Documaster,
Reader and SciCal use it. The finished program needs no SLAI folder and no Python on the computer or phone.

## Build

| What | How |
|---|---|
| Everything | double-click `applications\tools\packager\build-all.cmd` (`build-android-apps.cmd` makes only the phone apps). Finished files are gathered in `applications\_packages`. |
| One Windows installer | double-click `build-windows.cmd` in the application's folder. Result: `src-tauri\target\release\bundle\nsis`. |
| One Android app | double-click `build-android.cmd` in the application's folder. Result: `src-tauri\gen\android\app\build\outputs\apk\universal\debug`. |

Needed on the computer: Node.js, Rust with the Visual Studio C++ Build Tools, Python 3.13. For Android also Android Studio with **NDK (Side by side)** and
**Android SDK Command-line Tools**, and Windows Developer Mode. The first build of each application downloads its packages.

The installers and apps are not signed with a paid certificate, so Windows SmartScreen and Android ask for confirmation. The Android app is a debug build: good for
installing on your own phone, not for the Play Store.

## What happens

1. **trace**: starts the application, uses every feature that reaches into SLAI, and writes down which SLAI files Python really loaded
   (`packaging/slai-files.txt`, and `slai-files-android.txt` with only the phone's packages installed). Files that are only read as text, such as the agents'
   source that Governance lists, are not included.
2. **build**: freezes the application, those files and only the third-party packages named in `packaging/app.json` with PyInstaller. It stops, and names the file,
   if a packaged file imports something that is not packaged. For Android the same files go into one archive and Chaquopy supplies Python.
3. **smoke**: starts the finished engine outside the SLAI folder and uses the same features again. It fails if a feature fails, if the program writes in its own
   folder, or if a package slipped in that should not be there.
4. Tauri makes the installer or the `.apk` around it.

By hand, from an application's folder: `python ..\tools\package_app.py trace|list|build|smoke|android [--phone]`. `list` prints exactly what is packaged.

## An application's `packaging` folder

* `app.json`: what it is and what it carries (every key is explained in `core.py`). `agents` are the SLAI agents it runs; `agents_left_out` says why the others are
  not there, and the application shows that text.
* `exercise.py`: `serve()` starts the service, `exercise()` uses its features over HTTP. A new feature that uses another part of SLAI belongs here; otherwise the
  trace cannot know about it.
* `requirements-windows.txt`, `requirements-android.txt`: the Python packages.

## Bringing the Language agent (LANTRA) into Documaster or Reader

It was left out on 27 December 2026 because the checkpoint of 28 October did not improve summaries, intent recognition or search results in tests, and it adds
about 700 MB (the model and PyTorch). The code that uses it is still there. When a better model is ready:

1. In `packaging/app.json`, move `language` and `safety` from `agents_left_out` to `agents`, and add `torch` (and whatever `smoke` then names) to `packages`.
2. Add the checkpoint to `always`, add the packages to `requirements-windows.txt`, and extend `exercise.py` so that a summary by the agent is made.
3. Build. This is for Windows only: Android's Python has no PyTorch.
