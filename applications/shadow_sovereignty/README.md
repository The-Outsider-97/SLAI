# Shadow Sovereignty — the Planetary Atlas

An explorable, editable political atlas of the Shadow Sovereignty world, built like the other SLAI applications: a Python backend on the shared
server (`applications/tools`), a strict-TypeScript client on the shared UI kit, and the real **SLAI Spatial Agent** doing the spatial reasoning. It runs on
your computer only (127.0.0.1) and saves everything you change, including the undo history.

**Status:** runnable, with explicit data gaps. The source is raster artwork with no authoritative country registry, so the world starts with **931
unverified candidate regions** (not 931 countries) and one unpartitioned ocean. Editing is how you turn that into the canon you want.

## Start it

From the SLAI folder, inside SLAI's virtual environment:

```powershell
python -m applications.shadow_sovereignty --check     # says exactly what is missing, and how to fix it
python -m applications.shadow_sovereignty             # starts the atlas and opens your browser (port 8771)
```

`--check` and the start-up both **require the real SLAI Spatial Agent** (`src/agents/spatial_agent.py`, built through SLAI's own `AgentFactory`).
There is no substitute behind it: when the agent cannot be loaded the atlas does not start, and `--check` prints the actual reason.

Options: `--port`, `--data-dir`, `--no-browser`, `--config`, `--slai-root`, `--dev` (rebuild the web client first when it is out of date), `--build`, and the
desktop program's `--ready-line`, `--port-fallback`, `--exit-on-stdin-close` (see below). `python applications/shadow_sovereignty/run_shadow_sovereignty.py` starts it too.
Your data is kept in `%LOCALAPPDATA%\SLAI\Shadow Sovereignty` (or `$XDG_DATA_HOME/slai/shadow_sovereignty`). Settings that are not personal choices are in
`configs/config.yaml`.

## The desktop program

Like SciCal, Shadow Sovereignty can be installed as a Windows program (a Tauri 2 window around the same server). The installed program runs the atlas **inside
your SLAI checkout's own Python environment**, so the real Spatial Agent is used; when that environment cannot be used, the window says exactly why instead of
starting something lesser. Build it with `build-windows.cmd`. How it works, what is shared with the other applications and what is tested:
[docs/DESKTOP.md](docs/DESKTOP.md). A short guide for people who just use it: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## Using it

* **Explore.** Turn the globe, zoom, click a country; the side panel shows its size and place, its separate pieces, and — from the Spatial Agent — which
  territories share a border with it and which lie within a chosen distance. Search the list on the left (Countries, Oceans, Islands, Drawn features).
  *Globe* and *Atlas* (flat map) show the same world; without WebGL2 only the flat atlas is offered.
* **Edit** (top bar). A highlighted banner and the panel on the right show that you are editing. **Done** (top bar, banner and panel), **Esc** (steps back
  one level at a time, finally leaving) and the **Edit** toggle all leave Edit, always, even in the middle of a drawing or while the server is busy.
  Unfinished work is only dropped after you confirm. What you already applied is saved. See [EDITOR.md](EDITOR.md) for everything Edit can do, notably
  **Unite** (islands and distant lands included, they need not touch) and **Assign islands**.
* **Undo / Redo** (Ctrl+Z / Ctrl+Y), **History**, and **Settings**: theme and text size, how political ownership is shown (original picture, atlas
  borders, or every territory in colour; *Automatic* switches from the picture to colours after your first territorial change), picture quality,
  names, backups, project export and import.

## What is where

| | |
| --- | --- |
| `app.py`, `routes.py`, `world.py` | The server: settings, `AtlasApp` (preview → commit), the 20 API routes, and the world model with every edit operation |
| `slai_bridge.py` | The only connection to the Spatial Agent: validates drawn geometry, analyses selections, finds nearby and connected territories |
| `atlas.py`, `geometry.py`, `store.py`, `preferences.py`, `startup.py` | Reading the source data, grid geometry, persistence (shared `Database`), preferences (shared `Prefs`), `--check` (shared checks) |
| `data/` | The geography registry, hydrology and the three id rasters |
| `assets/maps/`, `assets/` | The map pictures in 1K, 2K and 4K (plus the 8K albedo), and the logo; served by the shared server |
| `src/client/` | The TypeScript client; `dist/` is its build (`npm run build`) |
| `src-tauri/`, `desktop.json`, `build-windows.cmd`, `requirements.txt` | The desktop program: the Tauri shell, the description the shared launcher build reads, the installer build |
| `docs/` | `USER_GUIDE.md`, `DESKTOP.md` |
| `tests/`, `tests_ts/` | Python and TypeScript tests |
| `tools/` | Offline scripts that rebuild or verify the map data |

What comes from `applications/tools` instead of being written again here: the HTTP server and its security, errors, validation, preferences, the
SQLite wrapper, configuration, SLAI discovery, `AgentHub` (agent loading, health and timing), the start-up checks, the build and the desktop launcher (`desktop.py`, `build/freeze_launcher.py`) — and, in the browser,
the DOM builder, API client, dialogs, toasts, menus, icons, theme, utilities and the 3D camera maths. From SLAI itself: the Spatial Agent.

The server (not the browser) owns every rule and every piece of geometry: the browser sends what you did, receives a *preview* of its effect (with
warnings), and only a confirmed preview is applied. A preview for an out-of-date revision is refused, so a stale one can never be applied.

## Build and test

```powershell
cd applications\shadow_sovereignty
npm install            # TypeScript and tsx, once
npm run typecheck      # strict TypeScript
npm test               # client logic (edit mode, codecs, model)
npm run test:py        # server logic, API and persistence
npm run build          # compiles the client to dist/
```

Rebuilding the map data (optional; needs Pillow, NumPy and SciPy, and the original texture folder):

```powershell
py tools/prepare_assets.py 'C:\path\to\Shadow_Sovereignty_Textures'     # writes assets\maps\ and data\
py tools/verify_assets.py
```

## Geographic precision and remaining data work

The input metadata reports a 2030×1014 source with one empty column cropped from each edge to a 2028×1014 working map. Its 8192×4096 textures are derived
from that source, not independently surveyed 8K geometry. The projection is a **source-preserving equirectangular assumption**.

Political ownership is one 2028×1014 partition: every land cell belongs to exactly one country and every water cell to an ocean region. Coastlines are
fixed; what you edit is who owns the cells. The baseline was found from the supplied land mask and border strokes by finding *candidate interiors*;
boundary pixels and tiny fragments may belong to no candidate, and are given to a neighbour within the same landmass. The bundled data has 4 continents,
307 islands, 931 candidate regions, 1 ocean, and traced hydrology of 207 river and 47 lake candidates. These counts are NOT canonical country or
island-nation counts. Abiarra, Astaria and Nurqan are preserved from red labels on the source atlas; their raster association is evidence, not verified
topology.

To finish the geography: compare each candidate with the physical atlas (Settings → surface *Physical atlas*), **Unite** the fragments that belong to one
country, **Assign** islands to the countries that own them, split or move borders where the strokes leaked, and name the result.
Keep a project export as your backup; re-import only into the same dataset version.

Island and continent names are the atlas's own and cannot be renamed; countries, ocean regions and drawn features have names you set.

## Celestial assumptions

All values are provisional visualisation settings, not canon or an astronomical ephemeris. Planet radius is 1 scene unit; the Moon's radius is 0.273,
its orbit 3.7 with 5.1° inclination. A single Sun lights every surface consistently; distances are compressed for viewing. Atmosphere is a visual rim
approximation and clouds and craters are procedural. Terrain relief uses the normal map; the silhouette is not displaced. Elevation mode shows the supplied
8-bit preview of the 16-bit height map and is not a precision measurement.

## Verification and limits

* Python: 72 tests (world operations on a small synthetic map, the real HTTP API through the shared server, persistence across restarts, the Spatial Agent
  bridge against a test double, and the atlas data). One test that uses SLAI's own geometry module is skipped where SLAI's dependencies are not importable.
* TypeScript: strict typecheck and 50 tests of the edit-mode state machine, the codecs and the client model.
* The original GLSL ES 3.00 shader compiled and rendered offscreen (`tools/verify_render.py`, `qa/`). That is not a browser WebGL2 certification.
* Hardware-accelerated rendering, touch gestures and Safari/Firefox have not been tested. No frame rate is claimed.
* The test double stands in for the Spatial Agent in tests only; the application never uses it.
