# Implementation and verification

12 December 2026 · [Authoring guide](AUTHORING.md) · [Example presentation](../examples/authoring-motion.spt) · [Companion SLAI pull request](https://github.com/The-Outsider-97/SLAI/pull/127)

## Guides and multiple presentations

13 December 2026 · [Workspace and layout instructions](AUTHORING.md#work-across-presentations) · [Native implementation](https://github.com/The-Outsider-97/SLAI/pull/129) · [Package specification](https://github.com/The-Outsider-97/SLAI/blob/afa19f33b81f048fc7061100b982e2d7fa6205d4/src/utils/presentation_formats/README.md#custom-guides-and-clipboard-transfers)

### Starting point and reuse

The editor at [SPT main 47857be](https://github.com/The-Outsider-97/SPT/commit/47857be056c31552a1eef490384239bf05c95f123c882a9e48a74c0465eb4df3) had a single presentation, four margins, grid and slide alignment, revision-bound proposals, native motion and morphs, and a SQLite recovery journal. Its text growth code already sent a measured-height amendment. The paired [SLAI-v.2.5 base b152d95](https://github.com/The-Outsider-97/SLAI/commit/b152d955bb33623b1c6a22c7534b3e2f7feba1db) lacked that argument and rejected `text_fit="grow"`. The [native companion afa19f3](https://github.com/The-Outsider-97/SLAI/commit/afa19f33b81f048fc7061100b982e2d7fa6205d4) restricts the amendment to height-only corrections on the expected undoable revision. Other changes still need normal edits.

[Writer c295ac9](https://github.com/The-Outsider-97/slai_writer/tree/c295ac932c7bdef4d2267c9e85e073526cd40f8c) supplied the pattern of an ordered SessionManager registry, a selected session, a tab strip and per-document save handling. SPT adapts the patterns in Writer’s session.py, docbars.ts, docctx.ts and docsave.ts. The shared server, shell, local client, dialogs, menu, icons and settings remain in applications/tools. Each tab owns an SPTDocument, its lock, autosave writer, proposals and show. Tabs share the existing upload catalog, explicit clipboard and assistant services. A single mounted editor restores cached slide data and a small view record. There is no new runtime dependency on Writer.

The editor scopes requests to `/api/docs/{sid}/`. The workspace endpoint manages activation, ordering, view data, reopening and batch closure. Mutations still check generation and revision. Reviews keep separate panels, selection scope and per-language ignore sets. Starting a share captures the original client, revision and slides. Presenter windows and audio channels carry the session ID. The legacy unscoped write route is for a single open session. This is a local, single-user application. Session routing prevents accidental crossover and does not provide separate user accounts or an authorization boundary between trusted local clients.

One snap index per gesture keeps sorted axis and dimension targets, a sparse grid for transformed geometry and bounded searches for adjacent gaps. The resolver converts screen pixels to points, excludes the moving IDs, and ranks candidates using distance, type, deterministic tie-breaking and a hold range. Grid placement is a fallback. The same resolver drives object and group manipulation, motion, editable vertices, guide placement and compatible drops. The existing timeline decides whether an edit belongs in a keyframe. The native document stores guide values and references. Snap settings, selected tabs and scroll offsets stay local.

### Reproduce the checks

Use [the paired setup](AUTHORING.md#run-the-paired-application). The Windows checks used Python 3.12.10, TypeScript, Node Playwright and local Chrome. Make TypeScript available on PATH and Node Playwright resolvable by Node. Use a configured local SLAI agent environment for the live-agent command. The broader working checkout contained additional presentation regression tests and the optional Writer proofreader. Counts overlap.

```powershell
Push-Location applications/spt
npm.cmd run typecheck
npm.cmd run build
Pop-Location
tsc.cmd -p applications/tools/tsconfig.json
python -X utf8 -c "from applications.tools.startup import client_changes; from pathlib import Path; s=Path('applications/spt');print(client_changes(s,s/'dist'))"
python -X utf8 -m pytest -p no:cacheprovider -q tests/presentation_formats applications/tools/tests applications/spt/tests -rs
python -X utf8 -m applications.spt.tests.browser
python -X utf8 -m applications.spt.tests.browser --agents
python -X utf8 -m applications.spt.tests.benchmark_workspace
python -X utf8 -c "from tests.presentation_formats.test_spt_studio import test_http_open_replacement_stale_guard_and_failed_upload_preserve_deck as run; [run() for i in range(20)];print('20 cycles passed')"
python -X utf8 -m pytest -p no:cacheprovider -q
```

| Check | Observed outcome |
| --- | --- |
| SPT and shared TypeScript, static build | Passed. The startup freshness check returned `[]` in both checkouts. npm warned about the environment’s http-proxy configuration. |
| Paired checkout | 283 passed, 14 skipped in 10.75 s. Three Python Playwright tests were unavailable and eleven desktop cases require POSIX. |
| Expanded working checkout | 385 passed, 17 skipped in 16.89 s. Four Python Playwright and two python-pptx cases lacked those optional packages. Eleven desktop cases require POSIX. Both pytest runs emitted the expected warning for a deliberately duplicated presentation.json. |
| Native and session coverage | Includes 17 guide, format, clipboard and text-growth cases and 13 session cases. Checks include stale revisions, simultaneous opens and saves, protected histories, cancellation, stale agent proposals, mismatched destinations and external changes. |
| Chrome workspace | Passed 25 snap assertions, physical drag and resize, guide management, preference changes, independent undo, timeline, selection and viewport restoration, multi-open, tab drop, keyboard, middle-click, reorder, Save As download, Save all, discard, reopen, delayed review, detached show isolation and restart. A 390 px viewport check verified page width. |
| Chrome regression | Passed inline text, editing and undo, morph pairs, motion and Bézier handles, recorded vertex changes, multiple uploads, SDRW previews, recovery, both screens, reduced motion and offline HTML. |
| Chrome with real SLAI agents | Passed scoped and privacy review, spelling correction, provenance recording, selective Reader import and undo. PyTorch emitted a pynvml deprecation warning. |
| HTTP rejection on Windows | The earlier intermittent reset was reproduced. The shared server now reads a bounded, previously unread small POST before closing a rejected connection. The existing rejection and stale-edit regression passed 20 consecutive iterations. |
| Repository-wide attempt | Collection stopped after two import errors in tests/test_splanner.py and tests/test_vqc_trainer.py. The SPlanner application module and train_vqc were unavailable. Pytest also warned about the TestGenerator initializer. No full-suite pass. |
| Hosted checks | All 17 jobs on [SLAI #129](https://github.com/The-Outsider-97/SLAI/pull/129/checks) reported zero executed steps. Hosted verification remains outstanding. |

The initial restart test exposed a SQLite reader holding a lock during session migration. The recovery cursor now closes before the layout and history IDs are transferred in one transaction. Repeated Chrome restarts then passed. A separate snap conflict check caught edge projection displacing an exact alignment. The resolver preserves exact matches and the test keeps that case.

### Measurements

One paired Windows run of the benchmark above at 1540 × 1000. These measurements describe the fixtures and this machine. Each scene uses rectangles, one third rotated by 30 degrees. After 200 warmup resolutions, each row covers 100 batches of 20 queries. Median and p95 refer to the average per query within each batch. They exclude SVG painting.

| Objects | Build once | Median query | p95 query |
| ---: | ---: | ---: | ---: |
| 50 | 1.5 ms | 0.020 ms | 0.030 ms |
| 250 | 3.1 ms | 0.085 ms | 0.100 ms |
| 1,000 | 11.5 ms | 0.290 ms | 0.450 ms |

- Chrome switched between two already visited tabs 24 times in a four-tab workspace. Median click to the next animation frame after activation was 17.4 ms, p95 20.7 ms. The interval included zero document fetches. This measures activation with small slides and excludes waiting for all images or previews to finish.
- The Python process opened 12 independently deserialized archives, each with 24 slides and 168 objects assembled from the morph example. Traced Python allocations after collection were 12.05 MiB with a 12.22 MiB peak. This excludes browser memory, prebuilt archive bytes and native allocations. There were no embedded media in this fixture.
- Across 240 server-only workspace switches with startup restoration disabled, median time was 0.0065 ms, p95 0.0067 ms. This measurement excludes HTTP and UI work.

### Limits

The session limit is 32 and the native guide limit is 2,048. Restored tabs use journaled snapshots. A process restart clears undo stacks, proposals, active shows and file permissions. Autosave cannot capture an uncommitted edit. An OS file handle chosen in the browser is for manual saves during that page session. A browser download can be acknowledged at launch only. Verify delivery if the browser blocks multiple downloads. The Windows reveal action was tested with an intercepted folder opener. The interactive OS save picker and alternate browsers were not exercised.

The baseline estimate uses text metrics and paragraph counts for compatible horizontal text. Complex wrapping and font substitution can change the visible baseline. Straight segments use direct projection. Curves and ellipses use sampled geometry. The moving point set is capped at 128 anchors per object and the spacing search looks up to 128 nearby entries on each side. Highly detailed drawings or very dense layouts can miss matches. Full assistive-technology certification, long-running memory tests and production readiness remain unverified.

### Changed files

Paths are relative to the named repository. The generated JavaScript mirrors the maintained TypeScript. No files were removed.

| Repository | Directory | Change | Files |
| --- | --- | --- | --- |
| SPT | `dist/js/spt/src/client/` | added | `tabs.js` |
| SPT | `src/client/` | added | `tabs.ts` |
| SPT | `tests/` | added | `benchmark_workspace.py`, `test_tabs.py`, `workspace.cjs` |
| SPT | `./` | modified | `README.md`, `server.py`, `workspace.py` |
| SPT | `dist/` | modified | `build.json`, `index.html`, `styles.css` |
| SPT | `dist/js/spt/src/client/` | modified | `assistant.js`, `clipboard.js`, `crop.js`, `main.js`, `margins.js`, `path.js`, `recovery.js`, `review.js`, `scene.js`, `share.js`, `show.js`, `slidelist.js`, `snap.js`, `sound.js`, `stage.js`, `timeline.js`, `uploads.js`, `vertices.js` |
| SPT | `docs/` | modified | `AUTHORING.md`, `VERIFICATION.md` |
| SPT | `src/client/` | modified | `assistant.ts`, `clipboard.ts`, `crop.ts`, `index.html`, `main.ts`, `margins.ts`, `path.ts`, `recovery.ts`, `review.ts`, `scene.ts`, `share.ts`, `show.ts`, `slidelist.ts`, `snap.ts`, `sound.ts`, `stage.ts`, `styles.css`, `timeline.ts`, `types.ts`, `uploads.ts`, `vertices.ts` |
| SPT | `tests/` | modified | `browser.cjs`, `test_workspace.py` |
| SLAI | `tests/presentation_formats/` | added | `test_spt_guides.py` |
| SLAI | `applications/tools/server/` | modified | `http.py` |
| SLAI | `src/utils/presentation_formats/` | modified | `README.md`, `spt_clipboard.py`, `spt_container.py`, `spt_document.py`, `spt_elements.py`, `spt_margins.py`, `spt_operations.py`, `spt_validation.py` |
| SLAI | `src/utils/presentation_formats/schemas/` | modified | `spt_1_0.json` |

## Object, glyph and slide morphs · 13 December 2026

[Open the example](../examples/morph-studio.spt) · [Try the workflows](AUTHORING.md#morphing-objects-and-text) · [Companion SLAI #128](https://github.com/The-Outsider-97/SLAI/pull/128) · [Native format, algorithms and references](https://github.com/The-Outsider-97/SLAI/blob/17872162a2a8999455e47c1998c446e524432e38/src/utils/presentation_formats/README.md#object-morphs-and-slide-routes)

### Architecture and scope

The initial editor on [SPT main](https://github.com/The-Outsider-97/SPT/commit/0b02b0f03e226b93247c524daeb015390ea4003460f840ba437937a2c87c815f) could change geometry inside one object if every key had matching IDs, controls and topology. Its slide effects composited full slides. This update preserves those tools and the [assistant work](https://github.com/The-Outsider-97/SPT/commit/f204b7013345ca68bc3dddf63f5a909170f27a1d852eaa5ddd2717990de1b4a5). [SLAI #127](https://github.com/The-Outsider-97/SLAI/pull/127) merged during development. The maintained [SLAI-v.2.5 release at 0d822d5](https://github.com/The-Outsider-97/SLAI/commit/0d822d5690275e539ef317688807219462cc25bc) and the original tested companion head 30066b0 had zero file differences.

The native scene compiler now resolves ordinary tracks, document geometry and world transforms before evaluating object pairs. Both animation and navigation call the same evaluator. The editor sends versioned trial requests, then commits through the ordinary animation or transition operation. The timeline shows the new track and its endpoint diamonds. The presenter and audience render the compiled scene through the existing SVG renderer. The export path samples that same scene for supported routes, including hidden links. Native packages contain only the authored instructions. An object remains selectable, editable and available to the assistant after serving as a morph endpoint.

### Results and reproduction

Windows, Python 3.12.10, fontTools 4.56, Node Playwright and local Chrome. Follow [the paired checkout instructions](AUTHORING.md#run-the-paired-application). The expanded checkout also contained Writer and extra regression tests. Counts from different runs overlap.

```powershell
Push-Location applications/spt
npm.cmd run typecheck
npm.cmd run build
Pop-Location
tsc.cmd -p applications/tools/tsconfig.json
python -X utf8 -c "from applications.tools.startup import client_changes; from pathlib import Path; s=Path('applications/spt');print(client_changes(s,s/'dist'))"
python -X utf8 -m pytest -p no:cacheprovider -q tests/presentation_formats/test_spt_morph.py applications/spt/tests/test_morph.py --tb=short
python -X utf8 -m pytest -p no:cacheprovider -q applications/tools/tests/test_server.py::AuthTests::test_rejected_post_does_not_leave_its_body_on_the_next_request --tb=short
python -X utf8 -m pytest -p no:cacheprovider -q tests/presentation_formats/test_spt_studio.py::test_http_open_replacement_stale_guard_and_failed_upload_preserve_deck --tb=short
python -X utf8 -m pytest -p no:cacheprovider -q tests/presentation_formats applications/tools/tests applications/spt/tests -rs
python -X utf8 -m applications.spt.tests.browser
python -X utf8 -m applications.spt.tests.browser --agents
python -X utf8 -m applications.spt.tests.benchmark_morph
python -X utf8 -m pytest -p no:cacheprovider -q
```

| Scope | Observed outcome |
| --- | --- |
| Focused morph cases | 43 passed. Covered arc alignment, contour area, Bézier handles, open and closed paths, holes, triangles, stars, glyphs and combining marks, missing fonts, SDRW, lifecycle, parallel pairs, seeking, hidden branches, interrupted Back, reduced motion, clipboard, deletion, recovery, corrupt inputs, stale edits, export and reopen. |
| Paired repositories | 253 passed, 14 skipped. Eleven require POSIX and three require Python Playwright. |
| Expanded checkout | 355 passed, 17 skipped. Eleven require POSIX, four Python Playwright and two python-pptx. Both suites warned about the deliberately duplicated archive member in the package rejection test. |
| Transport regression | Two earlier expanded runs had 353 passes and one failure. Windows aborted a reused HTTP connection after an unauthorized POST left its body unread. The original isolated case failed too. A new regression failed before the handler fix. Both isolated tests passed afterward. The handler closes the unconsumed request stream and retains reusable connections on a successful read. |
| Editor and generated files | SPT and shared TypeScript checks passed. The build completed and startup reported an empty change list. npm warned about an existing http-proxy setting. |
| Browser | Chrome verified selected IDs, sampled path bounds, undo/redo, text targets, explicit slide links, matching presenter and audience paths, offline forward and reverse playback, reduced motion and earlier workflows. The live agent run verified scoped privacy review, English correction, provenance, selective Reader import and undo. A dependency warned about deprecated pynvml. |
| Repository-wide run | Collection stopped at tests/test_splanner.py and tests/test_vqc_trainer.py. The imports applications.splanner.app and train_vqc were missing. Pytest also warned about the TestGenerator initializer. |
| Remote checks | The three SLAI Actions workflows reported failure with no recorded job steps at review time. The passing results above are local. |

### Timing

The example benchmark records one first call and 357 warm evaluations per scene. Durations include the Python scene compiler. Browser paint, network transport and exports are separate.

| Native scene | First call | Warm median | Warm p95 |
| --- | ---: | ---: | ---: |
| Rounded block into circle | 37.53 ms | 0.83 ms | 1.11 ms |
| O into circle | 746.10 ms | 0.87 ms | 1.22 ms |
| Three simultaneous cross-slide pairs | 17.83 ms | 1.73 ms | 2.12 ms |

The offline Chrome test at 1540 × 1000 counted 59.9 SVG updates per second over the two-second, three-pair route. The player skips repeated samples. This measures DOM updates on this machine. It provides no guarantee of screen refresh rate, live polling speed or performance on another deck. Cold font discovery and extraction can delay the first text morph. The exported player caps morph routes at 360 intervals, and uses an overall limit of 120,000 command samples and 32 MiB for serialized animation parts.

### Limits

- Outline and intersection tests are sampled. A geometric match can fail for deeply concave glyphs, conflicting anchors, degenerate outlines or unsupported drawings. The preview labels hybrid rendering and crossfades. The mechanism handles independent one-to-one pairs and chains. It does not infer a split of one object into several unrelated objects.
- Native text endpoints retain the application layout. Temporary outlines use a bounded layout implementation. Browser line breaking, per-run colors, decoration, automatic fitting, complex scripts and installed font variants can differ. The local run used fontTools with simple shaping. uharfbuzz was unavailable. The complex shaping path needs separate verification.
- Full-slide preview and exported branching use settled cue states for outgoing objects. Skipping ahead can settle the previous segment. Auto-matching is heuristic and ambiguous suggestions require confirmation. Reordering objects with identical names and content can still require manual links.
- Static exports preserve authored objects. PPTX output was checked structurally for reported omissions and the Fade element. Desktop PowerPoint playback and lossless conversion were not verified.

### File inventory for this update

No files were removed. Generated assets are listed separately by their dist paths.

#### SPT

**Added**

- `dist/js/spt/src/client/morph.js`
- `examples/morph-studio.spt`
- `src/client/morph.ts`
- `tests/benchmark_morph.py`
- `tests/test_morph.py`

**Modified**

- `README.md`
- `dist/build.json`
- `dist/index.html`
- `dist/js/spt/src/client/main.js`
- `dist/js/spt/src/client/motion.js`
- `dist/js/spt/src/client/player.js`
- `dist/js/spt/src/client/scene.js`
- `dist/js/spt/src/client/timeline.js`
- `dist/js/spt/src/client/transitions.js`
- `dist/js/spt/src/client/vertices.js`
- `dist/styles.css`
- `docs/AUTHORING.md`
- `docs/VERIFICATION.md`
- `server.py`
- `share.py`
- `src/client/index.html`
- `src/client/main.ts`
- `src/client/motion.ts`
- `src/client/player.ts`
- `src/client/scene.ts`
- `src/client/styles.css`
- `src/client/timeline.ts`
- `src/client/transitions.ts`
- `src/client/types.ts`
- `src/client/vertices.ts`
- `tests/browser.cjs`
- `tests/browser.py`

#### SLAI

**Added**

- `src/utils/presentation_formats/spt_glyphs.py`
- `src/utils/presentation_formats/spt_morph.py`
- `src/utils/presentation_formats/spt_morph_geometry.py`
- `src/utils/presentation_formats/spt_morph_routes.py`
- `src/utils/presentation_formats/spt_morph_spec.py`
- `tests/presentation_formats/test_spt_morph.py`

**Modified**

- `applications/tools/server/http.py`
- `applications/tools/tests/test_server.py`
- `requirements.txt`
- `src/utils/presentation_formats/README.md`
- `src/utils/presentation_formats/schemas/spt_1_0.json`
- `src/utils/presentation_formats/spt_animations.py`
- `src/utils/presentation_formats/spt_clipboard.py`
- `src/utils/presentation_formats/spt_container.py`
- `src/utils/presentation_formats/spt_document.py`
- `src/utils/presentation_formats/spt_elements.py`
- `src/utils/presentation_formats/spt_interchange.py`
- `src/utils/presentation_formats/spt_interpolation.py`
- `src/utils/presentation_formats/spt_operations.py`
- `src/utils/presentation_formats/spt_playback.py`
- `src/utils/presentation_formats/spt_pptx.py`
- `src/utils/presentation_formats/spt_rendering.py`
- `src/utils/presentation_formats/spt_timeline.py`
- `src/utils/presentation_formats/spt_transitions.py`
- `src/utils/presentation_formats/spt_validation.py`

## Assistant follow-up · 13 December 2026

The follow-up builds on [SPT main at 0b02b0f](https://github.com/The-Outsider-97/SPT/commit/0b02b0f03e226b93247c524daeb015390ea4003460f840ba437937a2c87c815f) after the [original authoring PR](https://github.com/The-Outsider-97/SPT/pull/1) merged. Its tree matched the previously tested SPT head `14afc57`. The maintained SLAI baseline remains `a6b31a6` with [the required companion at 30066b0](https://github.com/The-Outsider-97/SLAI/commit/30066b0aeba0e07c914e640b271a2b1989e0ba6b).

### Findings and changes

- **Privacy coverage.** A synthetic email in the final block of a 503-block request was missed by the original integration. It reported all 503 scanned. With the same SLAI Privacy Agent, the revised code found that email in the last batch. It totals the agent's scanned-node counts, flags limits, validates returned locations and removes previews. An agent can still miss sensitive information.
- **Accepted edits.** Bounded proposals belong to one open deck and revision. The editor checks the version after agent calls and when applying. Multi-field fixes coalesce into one native operation per changed object or slide. Locked objects, overlaps, invented replacements, duplicate picks and stale proposals are refused. Tests cover reopening identical bytes, editing during a slow request, late responses, Unicode selection offsets, metadata and undo.
- **Document import.** Reader previews show partial extraction, selected slide counts and full speaker notes. The native text renderer auto-fits imported headings and bodies. An empty slide containing notes survives import. The actual live import test used Markdown.
- **Language and provenance.** English can run directly through SLAI when Writer is absent. With Writer present, the same integration also uses Writer's checking layer and default dictionary directory. Dutch rules corrected extra spacing. The companion Dutch word list contained only a line break. A temporary dictionary fixture verified discovery and a sample replacement. This does not measure Dutch spelling accuracy. The audit view shows revisions and providers, withholds records on failed verification and distinguishes a failed provenance mirror from a failed ledger write.

### Reproduce the follow-up

Use the paired checkout in [the guide](AUTHORING.md). The optional live browser test invokes real agents with synthetic content. Use a test checkout because the Provenance Agent can write an audit mirror to the SLAI store.

```powershell
Push-Location applications/spt
npm.cmd run typecheck
npm.cmd run build
Pop-Location
tsc.cmd -p applications/tools/tsconfig.json
python -m applications.spt --check
python -X utf8 -m pytest -p no:cacheprovider -q tests/presentation_formats applications/tools/tests applications/spt/tests -rs
python -X utf8 -m applications.spt.tests.browser
python -X utf8 -m applications.spt.tests.browser --agents
python -X utf8 -m pytest -p no:cacheprovider -q
```

| Scope | Results |
| --- | --- |
| Paired repositories | 209 passed and 14 skipped. Eleven desktop tests require POSIX and three browser tests require Python Playwright. |
| Expanded local suite with the optional Writer implementation and additional presentation regressions | 310 passed and 17 skipped. Eleven require POSIX, four Python Playwright and two python-pptx. One intermediate run had 309 passes and a Windows socket abort in the shared oversize upload test. The test passed in isolation and the full targeted rerun passed unchanged. |
| TypeScript and launch | SPT and shared TypeScript checks passed. The generated client matched the source manifest. All six registered components loaded in the Writer-equipped checkout. A redirected Windows console needed escaping for Unicode log markers. npm warned about an existing proxy configuration. |
| Chrome via Node Playwright | Passed slide checks, navigation, delayed responses, authoring, motion, file drops, recovery, presenter and audience views, and offline HTML. The live agent workflow passed both with and without Writer. It reviewed a selection and the whole deck, opened the flagged speaker notes, applied a correction, verified the ledger and imported only a selected slide. Agent loading emitted a dependency warning about deprecated pynvml. |
| Full SLAI collection | Two errors remain in `tests/test_splanner.py` and `tests/test_vqc_trainer.py` because `applications.splanner.app` and `train_vqc` are unavailable. Pytest also warned that the existing TestGenerator class has an initializer. The full suite did not run. |

The focused runs overlap. Both emitted the expected duplicate archive member warning from the package rejection test. The 21 new review test cases are included in those totals. Results are local.

## Stage 1 · core authoring, motion and startup · 15 December 2026

This update covers the first stage (the P0 items) of the core-authoring specification: the baseline, one motion model, draft-aware recovery and the Home page. The keyframe-authoring expansion, rich text, shapes and the Data ribbon are later stages and are **not** part of this report.

### Baseline

| Item | Value |
|---|---|
| Repository | The author's Windows PC, `G:\GAIA\AI\SLAI`, branch `desktop-sync-20261204` |
| Starting commit | `c8c30da9754040e9a6edb1dbb3fc9e6b0a3e319e` (templates and ribbon) |
| Python and browser | Cloud workspace: Python 3.13, headless Chromium 158 (Playwright). The PC's own Linux VM has Python 3.10 without Playwright, so its browser tests skip. |
| Baseline suite before any change | One known failure: `test_original_release_fixture_round_trips_byte_for_byte` (a zlib difference that passes on the PC). One timing race in a test (`test_template_editing_mode_opens_a_copy…`): a late scroll event closed the More menu before the click. The test now waits for the scroll to settle. It is not a user-visible bug. |

### Architecture and duplication map

Nothing was rebuilt. Each feature uses what was already there:

| Need | Reused | Added |
|---|---|---|
| Authoritative animation data | `slide["timeline"]["tracks"]`, `evaluate_timeline`, `compile_slide` (one evaluator for the editor preview, the live show, the audience view and the offline web copy) | a layer contract, a path group guard, two conversion operations |
| Editing | `SPTDocument.apply`, revision guard, undo/redo, `set_motion_path` | `convert_path_to_keyframes`, `convert_keyframes_to_path`, `_guard_motion` |
| Recovery | the SQLite `studio.sqlite` journal, `AutoSave`, session transfer on restart | tables `drafts`, `recents`, `favorites`, column `snapshots.document` |
| Client | `tabs.ts`, `recovery.ts`, `timeline.ts`, `kit.ts` dialogs and glyphs | `draftlog.ts`, `home.ts` |

### One animation model: layers and transform order

A slide's tracks are the single source. Evaluation order for an object is fixed:

1. the base element,
2. the **property layer**: keyframe tracks (x, y, size, rotation with pivot, scale, opacity, colors, text styling). Values live in property space,
3. the **motion layer**, last and additive: shift, path, zoom, spin and path-turn offsets.

The Keyframe Timeline is the temporal and property view. Motion Path is the spatial view of the same tracks, shown as one **Path** row of round waypoint keys. A path is a *group* of tracks (`path_x`, `path_y`, optional `path_turn`) that always change together. Spatial interpolation (the route) is independent of easing (the timing along it).

What changed because of two reproduced faults:

| Fault in the baseline | Fix |
|---|---|
| A key recorded from the displayed position on an object that also had a path stored the path's offset again (x = 500 where 300 was meant). | Recording reads the property layer only: the preview response carries a `core` frame computed with `compile_slide(motion=False)`. |
| Changing only the duration of `path_x` through the sequence operation pulled the object off its route and left a stale recipe. | `guard_paths` refuses an edit that splits or stales a changed path group: "A motion path moves as one: …". Unchanged legacy groups are skipped, so old decks stay readable and editable. |

Conversion is explicit, never an approximation. **Path → keys** writes x, y and (when the path turns) rotation keyframe tracks, relative, rotation pivot 0.5/0.5, and is exact (largest difference from the original path over 70 sampled instants and 6 path variants: 6e-14). **Keys → path** only converts keys that are exactly a path (relative x/y, same offsets, duration, delay and repeat, first keys at 0, one simple easing); otherwise it refuses and says why. Each conversion is one undo step. A converted deck saves and reopens unchanged.

Tolerance for verification: preview, live show, audience copy and offline web copy are compared at the same timestamps; the first three are identical, and the offline copy is sampled at its step, so its difference is bounded by the distance travelled in one sample.

### Draft-aware recovery

A **draft** is the list of operations that would finish work not yet in the document, plus what the document held when it began. It is bound to its presentation (session), base revision, target and schema version, and has a sequence number and an integrity digest.

| Kind | Key | Captured from |
|---|---|---|
| `text` | `text:<element>` | text typed on the slide (also IME composition) |
| `fields` | `fields:<slide>` | format-panel fields changed but not applied |
| `gesture` | `gesture:<slide>` | the last valid candidate of a move, resize, scale or turn |
| `keyframe` | `keyframe:<element>:<property>` | a key value typed in the timeline |

Lifecycle: `pending` → `committed` (the edit landed and the revision advanced) / `canceled` / `superseded` (a newer sequence number). Only the newest draft per key is kept. Bounds: 256 KB per draft, 24 open drafts per presentation, 200 in total, 40 closed ones kept. A bad digest marks a row `damaged`; it can be discarded but never restored.

**Maximum loss window.** Committed edits are in server memory at once and in a recovery copy within two seconds of the edit (continued editing is bounded by the interval setting, one minute by default). Work still in the browser is written at most about 400 ms after the last change plus one round trip, and the write is on disk when it is acknowledged. It is flushed immediately on blur, tab switch, window switch, visibility change and before a presentation is switched or Home is shown. On `pagehide` the browser is asked to finish a keep-alive request, which is best effort. While an IME is composing, nothing is written for the half word. Measured cost: an acknowledged 2 KB draft write takes a median 0.56 ms (95th percentile 0.88 ms) in the benchmark below.

**Recovery.** On opening, unfinished edits of the open presentation are offered with a preview and **Restore** or **Discard**. Restoring applies the operations as one ordinary edit (one Undo takes it back) and is idempotent. If the presentation changed after the edit began, the person is asked before anything is applied ("Restore anyway"). A draft whose target is gone stays pending and is never applied silently. Drafts follow a restart (session transfer) and follow recovering a closed presentation. They never reach another presentation.

Status wording: *Pending edits* (still on the way), *Recovery copy saved* (kept by SPT, not a file), *File saved · name*, *Download started · name*, *Draft recovered*, *Save failed*. Autosave off shows *Autosave disabled* and no draft is accepted.

### Home

Home is a view of the workspace, not a document. It covers the ribbon and work area while the title bar and status bar stay. Showing it first finishes a half-typed field and flushes drafts, closes nothing, stops no autosave or slide show, and makes the editor behind it inert. Choosing a tab, **Open…**, **New blank**, **Templates** or pressing Escape leaves it.

| Section | What it does |
|---|---|
| Recovered | Unsaved work and unfinished edits of closed presentations: **Preview** (first slide), **Compare** (added, removed and changed slides against the open copy or the last file save), **Recover**, **Restore edit**, confirmed **Discard** |
| Favorites | Pin or unpin with the star; sort by your order (with Move up and down), name or date pinned; kept when the history is cleared or pruned |
| Latest | One entry per document (by document id, so a renamed or re-opened file is not listed twice), with its availability: *Open in a tab*, *Recovery copy* or *Not available*; confirmed **Clear history** |
| Top bar | Search, **New blank**, **Templates**, **Open…** (several files at once), **Show on start** |

Start-up: Home opens by default. It does not open when the program was launched with a file (that file opens at once), when **Show Home on start** is off (Home bar or Autosave settings), or when **Restore open presentations on startup** has restored a workspace. When Home opens, the older recovery dialog stays away because Home lists the same things.

### Schema and migration

`.spt` files are unchanged: workspace preferences, drafts, recents and favorites live in `studio.sqlite`, outside the package. The database gains tables `drafts`, `recents`, `favorites` and a nullable column `snapshots.document` (added with `ALTER TABLE` when missing; older rows have no document id and simply do not appear in Latest). The autosave preference set gains `home` (default true). The motion layer contract adds no format version because stored tracks are the same; the new guard only restricts *new* edits.

New operations: `convert_path_to_keyframes`, `convert_keyframes_to_path`. New routes: `POST drafts`, `drafts/close`, `drafts/discard`, `drafts/restore`, `GET drafts`, `GET home`, `POST home/favorite`, `home/clear`, `home/open`, `GET recovery/preview`, `recovery/compare`.

### Reproduce

From the repository root:

```
cd applications/spt && npm run build && npx tsc -p tsconfig.json --noEmit
PYTHONPATH=.:tests/presentation_formats python -m pytest -q -p no:cacheprovider -c /dev/null --rootdir=tests/presentation_formats --confcutdir=tests/presentation_formats tests/presentation_formats applications/spt/tests applications/tools/tests/test_server.py
PYTHONPATH=. python applications/spt/tests/benchmark_drafts.py
PYTHONPATH=. python applications/spt/tests/benchmark_workspace.py
```

New tests: `test_spt_motion_unified.py` (19), `test_spt_motion_unified_browser.py` (4), `test_spt_recovery_home.py` (15), `test_spt_recovery_home_browser.py` (6). Test helpers now step past Home (`open_editor(page, url, home=True)` keeps it).

| Where and command | Result |
|---|---|
| Cloud workspace, Python 3.13, headless Chromium 158: the full command above | 423 passed, 1 failed. The failure is the byte-for-byte legacy fixture, whose compressed bytes differ with that machine's zlib. It passes on the author's PC. |
| Same workspace: `npx tsc -p tsconfig.json --noEmit` in `applications/spt`, then `npm run build` | No type errors; `dist/` rebuilt. |
| Same workspace: `python applications/spt/tests/benchmark_workspace.py` (Node Playwright: guides, tabs, snapping, restart) | Passed. 24 cached tab switches to animation frame: median 108 ms, 95th percentile 123 ms, no document fetches. |
| Same workspace: `python applications/spt/tests/browser.py` (older Node suites, including restart recovery now done from Home) | Passed, all stages. |
| Same workspace: `python applications/spt/tests/benchmark_drafts.py` | 300 acknowledged 2 KB draft writes: median 0.56 ms, 95th percentile 0.88 ms, max 2.8 ms. Reading and verifying a stored draft: 0.2 ms. The per-presentation limit refused 276 of 300 distinct targets, as designed. |
| Motion tests | 19 server tests: the two baseline faults, group guard, legacy decks, layer order, lossless conversion over 6 path variants (largest difference 6e-14), one undo per conversion, plain round trip over 3 easings, parity of editor preview, live show and offline copy at the same timestamps. 4 browser tests: the Path row, key not doubled, convert and undo. |
| Draft and Home tests | 15 server tests (durable acknowledgement, newest only, lifecycle, bounds, damaged rows, recovery disabled, restore as one undo step and idempotent, conflict needs confirmation, missing target stays pending, no cross-document leakage, restart, recovering a closed session, Latest deduplication, favorites, availability, preview and compare). 6 browser tests: Home by default and closing nothing, launch with a file, Show-on-start setting, favorites and clear history, unfinished typing surviving a stop and returning as one undoable edit, IME composition, reload offer and the changed-deck confirmation. |

Not run: the editor in a Windows browser, browser zoom other than 100%, Windows display scaling, and the PC's Python 3.10 VM (it has no Playwright, so browser tests skip there). No claim is made that the full suite passed on the PC.


### Known limitations and remaining work

- The keyframe-authoring expansion is **not** done: multi-select and range select, dragging key groups, numeric times with snapping, copy and paste, reverse, per-segment curves with a graph editor, preview isolate and loop, presets and the Animation Painter. This was Stage 2 and is done; see the next section.
- Rich text, parametric shapes and the Data ribbon were Stage 2 and are done; the table and chart placeholder is gone.
- A browser crash with a keep-alive request that never leaves can still lose up to about 400 ms of typing. Drafts need autosave on.
- Escape in the on-slide text box still commits the text. Cancel-on-Escape belongs with rich text.
- Home was checked in headless Chromium on Linux at 1280 and 1440 pixels. A Windows browser, zoom other than 100% and display scaling were not run.
- Nothing here is committed or pushed.

### Files changed in this stage

SPT (`applications/spt`): `server.py`, `workspace.py`, `src/client/{draftlog,home,main,recovery,tabs,stage,timeline,path,types}.ts`, `src/client/index.html`, `src/client/styles.css`, the rebuilt `dist/`, `tests/{benchmark_drafts.py,browser.cjs,workspace.cjs,test_workspace.py}`, `examples/unified-motion.spt`, `examples/screenshots/{home-recovered,unified-path-row}.png`, `docs/*`, `README.md`.

SLAI core: `src/utils/presentation_formats/{spt_paths,spt_operations,spt_document,spt_rendering}.py`.

Tests: `tests/presentation_formats/{test_spt_motion_unified,test_spt_motion_unified_browser,test_spt_recovery_home,test_spt_recovery_home_browser,test_spt_studio,test_spt_templates_browser}.py`.

## Stage 2 · text, keyframes, shapes and Data · 15 December 2026

This stage covers the rest of the core-authoring specification: professional text editing (2a), the keyframe-authoring expansion (2b), shapes and symbols (2c), the Data ribbon (2d) and this integration report (2e). Broader release and interoperability work is out of scope and **not** claimed.

### Baseline

Same as Stage 1: the author's PC, `G:\GAIA\AI\SLAI`, branch `desktop-sync-20261204`, starting commit `c8c30da9754040e9a6edb1dbb3fc9e6b0a3e319e`. Nothing is committed or pushed. Checks ran in the cloud workspace (Python 3.13, headless Chromium 158); the PC's own Python 3.10 VM has no Playwright, so browser tests skip there.

### Architecture and duplication map

| Need | Reused | Added |
|---|---|---|
| Text | `payload["paragraphs"]`, `SPTDocument.apply`, the on-slide editor and draft log | `spt_richtext.py` (run and paragraph styles, lists, find/replace), `textmodel.ts`, `richtext.ts`, `findreplace.ts` |
| Keys | the Stage 1 track model and one evaluator | `spt_keys.py`, `spt_timeline.py` additions, `keytools.ts`, `timeline.ts` (select, move, copy, reverse, curve, loop, presets) |
| Shapes | `insert_shape`, element validation, the geometry evaluator and the PPTX/SVG exporters | `spt_shapes.py` (catalogue of parametric presets, server-derived geometry and handles), `shapes.ts` (gallery, handles) |
| Data | one new drawing layer, `spt_draw.py`, shared by charts, diagrams, connectors, table drawings, the SVG export and the PPTX export; `compile_slide` for the client | `spt_charts.py`, `spt_tables.py`, `spt_diagrams.py`, `spt_connectors.py`, `spt_import.py`, `spt_data_ops.py`, `data.ts` |

There is one drawing path: layout runs on the server as a pure function of the stored payload and the size, so the editor, the live show, the web copy, SVG and PPTX never disagree. Charts, diagrams and connectors do not have a second renderer on the client.

### Schema and migration

- **New manifest feature `data-objects-v1`.** It is added to `requires` only when a diagram or connector exists, a chart uses a new type or extra options, or a table has options or rich cells. Plain legacy line, bar and pie charts and plain tables still open in older readers.
- **Chart types.** `bar` now means horizontal bars; vertical bars are `column`. `add_chart` defaults to `column`. Older files that used `bar` are read as before; only the meaning in the editor's list changed.
- **Table cells** may be text, a number or null (older files) or an object with style keys. The legacy `{"text","style":"bold"}` form is still accepted.
- **Connectors** store `start` and `end` as `{element_id, anchor}` or a free `{x,y}`. Their stored bounds are refreshed after every edit. Deleting a target turns the end into a free point; duplicating or pasting a slide rebinds them; a target must be on the connector's own slide.
- **Shapes** keep `payload.shape` and `payload.params`; `geometry`, `contours` and handles are derived on the server.
- **Imported data is a snapshot.** It stores the file name, format, a 16-character digest and the row count, not a live link.

New operations: `insert_chart`, `set_chart`, `insert_table`, `edit_table`, `insert_diagram`, `set_diagram`, `insert_connector`, `set_connector` (plus the 2a, 2b and 2c operations listed in `docs/AUTHORING.md`). New routes: `POST data/import`, `POST data/preview`, `GET data/tables`.

### Reproduce

From the repository root:

```
cd applications/spt && npm run build && npx tsc -p tsconfig.json --noEmit && cd ../..
PYTHONPATH=.:tests/presentation_formats python -m pytest -q -p no:cacheprovider -c /dev/null --rootdir=tests/presentation_formats --confcutdir=tests/presentation_formats tests/presentation_formats applications/spt/tests applications/tools/tests/test_server.py
PYTHONPATH=. python applications/spt/tests/browser.py
python -X utf8 -m applications.spt.tests.benchmark_keys
python -X utf8 -m applications.spt.tests.benchmark_data
python -m applications.spt.examples.make_stage2_demo      # rebuilds the demo deck and the sample data files
```

New tests: `test_spt_richtext` (27) and `test_spt_richtext_browser` (6); `test_spt_keys` (18) and `test_spt_keys_browser` (4); `test_spt_shapes` (14) and `test_spt_shapes_browser` (2); `test_spt_data` (42) and `test_spt_data_browser` (4).

### Results

| Where and command | Result |
|---|---|
| Cloud workspace, the full pytest command above, run after all of 2a–2e (final run) | 541 tests: 540 passed, 1 failed in 161 s. The failure is `test_original_release_fixture_round_trips_byte_for_byte`, the known zlib difference (passes on the PC). An earlier run of the same command had two further failures, both fixed: a demo-deck test that was run before it was finished, and `test_browser_author_arrange_image_undo_download_and_reopen`, which read the position before the last drag step had landed (it now waits 500 ms). |
| Same workspace: `python applications/spt/tests/browser.py` (Node stages morph, show, author, restart, web, review) | Passed, all stages, after the `author` stage was updated to pick the shape from the new gallery. |
| Same workspace: `npx tsc -p tsconfig.json --noEmit`, `npm run build` | No type errors; `dist/` rebuilt. |
| `benchmark_keys` (40 tracks × 12 keys, one gesture moves 400 keys) | One group edit with validation and undo record: median 119 ms, worst 232 ms. One compiled frame with 40 animated objects: median 6.4 ms, worst 8.2 ms. All offline samples for the slide: median 1.1 s. Memory 8.2 MB retained, 14.1 MB peak. |
| `benchmark_data` | Chart layout 3–24 ms at the largest data sizes (radar 23.5 ms worst). Diagram layouts 0.5–3 ms at 60 nodes. Table resolve at 200 × 50 cells: 29 ms. One table-cell edit: 21.6 ms. One chart-option edit: 15.6 ms. Compile of a slide with 4 charts and a 100 × 20 table: about 94 ms. Memory 1.1 MB retained, 3.0 MB peak. |
| LibreOffice 7+ opening an exported PPTX of the demo content | Checked by eye once: real table with a merged cell, pie and donut, diagram and connector drew correctly. This is not an automated test and says nothing about PowerPoint itself. |

### Fixtures and demo

- `examples/stage2-demo.spt`: eight slides. Formatted text (bold, italic, underline, colour, super and subscript, numbered, nested and bulleted lists, alignment and spacing); eight parametric shapes; every chart family (column, stacked column, line, area, pie, donut, scatter, radar, heatmap); a table with merged header cells; hierarchy, process, timeline, cycle, pyramid, matrix and relationship diagrams; four connectors with a shape that moves along a motion path.
- `examples/data/sales.{csv,tsv,json,yaml,xlsx}`: the same figures in each import format.
- `examples/authoring-motion.spt` and `examples/unified-motion.spt` remain the motion and path fixtures.
- Screenshots in `examples/screenshots/`: `stage2-data-tab.png`, `stage2-chart-dialog.png`, `stage2-demo-deck.png`.

### Known limitations

- Data from a file is a snapshot. To refresh, choose the file again; the editor shows what changed and asks first. There is no live link to a file or a spreadsheet.
- Table formatting is per cell, not per run of text inside a cell.
- A shape whose vertices were edited by hand no longer follows its settings (it is a free outline from then on).
- PPTX: charts, diagrams and connectors leave as groups of native shapes, not editable PowerPoint charts, and a connector will not stay attached in PowerPoint. Each is listed as an approximation in the export report. A table cannot be rotated in PPTX.
- Dragging a connector on the slide moves nothing (it snaps back); change its ends in the object panel or the Data tab.
- The editor was checked in headless Chromium on Linux only. A Windows browser, zoom other than 100%, display scaling and PowerPoint itself were not run.
- Nothing here is committed or pushed.

### Files changed in this stage

SLAI core, `src/utils/presentation_formats/`: new `spt_richtext.py`, `spt_keys.py`, `spt_shapes.py`, `spt_draw.py`, `spt_charts.py`, `spt_tables.py`, `spt_diagrams.py`, `spt_connectors.py`, `spt_import.py`, `spt_data_ops.py`; changed `spt_operations.py`, `spt_elements.py`, `spt_validation.py`, `spt_container.py`, `spt_document.py`, `spt_rendering.py`, `spt_animations.py`, `spt_timeline.py`, `spt_clipboard.py`, `spt_interchange.py`, `spt_pptx.py`.

SPT, `applications/spt`: `server.py`, `share.py`, `workspace.py`, `src/client/{textmodel,richtext,findreplace,keytools,timeline,shapes,data,scene,main}.ts`, `src/client/index.html`, `src/client/styles.css`, rebuilt `dist/`, `tests/{browser.cjs,benchmark_keys.py,benchmark_data.py}`, `examples/{stage2-demo.spt,make_stage2_demo.py,data/*,screenshots/stage2-*.png}`, `docs/*`, `README.md`.

Tests: `tests/presentation_formats/test_spt_{richtext,richtext_browser,keys,keys_browser,shapes,shapes_browser,data,data_browser,studio}.py` and `test_spt_data.py`'s demo check.

## A real deck as a test · `examples/shakespeare.spt` · 15 December 2026

A 20-slide talk about William Shakespeare, built in the Executive Red template through the same operations the editor sends (`python -m applications.spt.examples.make_shakespeare`). It has speaker notes on every slide, five sections, four divider slides, hierarchy, process and timeline diagrams, a donut, a pie and a column chart, two tables (one with merged cells), connectors, a motion path, type-on text, fly-in and zoom-in effects, and slide transitions. Facts were checked against the Folger, the Internet Shakespeare Editions chronology, Shakespeare's Globe, the Kennedy Center, Poets.org and History.com; the dates of the plays are scholars' estimates and the deck says so.

I looked at all 20 slides in the editor (`screenshots/shakespeare-deck.png`) and stepped through the deck in a show with real animation timing: 26 steps, no console or page errors, and the star, the typed words and the four speech bubbles appeared as planned. Not checked: PowerPoint itself, other browsers, and sound.

Problems the deck showed, and what changed:

| Problem | Fix |
|---|---|
| Charts and diagrams were always blue, orange and green, whatever the deck's colours (red on red-and-black slides). | A theme may now carry `chart`: 3 to 12 series colours. The four coloured built-in templates have one; a deck with none keeps the colour-blind-safe default set. The live preview in the Data dialogs uses the deck's colours too. A heatmap now shades from the first colour. |
| Timeline labels near either end ran past the edge of the drawing, and their type stayed small however large the drawing was. | Labels are fitted inside the drawing; type grows with the width (12 to 20 points). Process boxes and their type may be larger (up to 220 × 120 points and 22 points). |
| Long category names on a column or line chart were cut ("Back in St…") and turned at an angle. | They break over up to three lines; the plot makes room. A single word too long for its slot still turns, as before. |
| Words in a speech bubble ran over its tail; in a star, heart or cloud, over the points. | Presets now store `text_frame`, the part of the box inside the outline. The editor, the show, the web copy, SVG and PPTX all use it, and the on-slide text editor sits where the words show. A shape with edited vertices loses its frame with its preset. |
| A line break inside a run (for example the sample text of every template, or text typed with Shift+Enter) came out as one line in SVG, and as a raw new line inside the PPTX text. | SVG draws one line per break; PPTX writes a real break. |
| On the Organic Earth title slide the author and date sat on top of the green hill. | The hills sit lower. |
| The `author` browser stage and one Studio test were out of date or too early (see the Stage 2 section). | Updated. |

Tests: `tests/presentation_formats/test_spt_shakespeare.py` (12 tests: the deck, its round trip and exports, the colours, timeline and axis labels, the text frame in the editor, SVG and PPTX, and line breaks). The full suite as listed above: 553 tests, 552 passed, and the one known failure is the zlib byte-compare test that passes on the PC. The Node browser suite passed in all stages. Run once, in the cloud workspace.

## Dark appearance, tab colour and End show · 15 December 2026

Three things the user asked for after trying the Shakespeare deck on the PC:

- **End show returns to the project.** It used to reload the app, and with "Show on start" on, that landed on Home. The reload now carries `?resume=1`: the editor opens on the deck that was open, Home stays away, no recovery offer appears, and the address is cleaned. A normal start still opens Home.
- **Dark appearance is dark.** The shared shell keeps the top bar, ribbon and status bar white in both appearances, and Home used colour names that the shared sheet does not define, so it stayed white with pale borders. SPT's `styles.css` now lets the bars follow the appearance (`light-dark()`, so Light, Dark, High contrast and the system setting all work and Light is unchanged), gives Home a surface and ink colour, a visible border colour, and softens the pure-black workspace. The shared `shell.css` and SLAI Writer are untouched.
- **The open tab is the buttons' yellow** (it was green), in Light and Dark; focus ring and drop outline use the accent and focus colours.

Tests: two new browser tests in `test_spt_recovery_home_browser.py` (a real Present then End show; computed colours of bars, Home and tab in Light and Dark, with readable text). The first fails against the old behaviour. Full suite: 556 tests, 555 passed, and the one failure is the known zlib byte-compare test that passes on the PC. The Node browser suite passed in all stages. Looked at in the editor and on Home, in both appearances. Not checked: the system-setting dark path in a browser (it uses the same `light-dark()` rules), Windows browsers, and the rich-text bar and dialogs in dark beyond what the shared styles already do.

## Production readiness, stage 1 of SPT_02 · 16 December 2026

SPT_02 is a large specification, so it is being done in stages. Stage 1 is its P0 section (3 and 4.1) and the parts of 4.2 and 4.4 it depends on. **Not done yet:** advanced styling (5), layers, Slide Sorter, Outline and sections (4.3, 4.4), motion and morph refinements (6), performance and snapshot storage (7.1), security hardening and encryption (7.2), PowerPoint import and export (8), SGEO and structured formats (9), intelligent authoring (10), and the P3 decisions (11). Nothing below claims any of them.

Baseline: the desktop repository (HEAD `c8c30da`, many uncommitted files) matched the working copy file for file before the work began. The audit's `ad48634`/`7ea27de` revisions were not used.

| Finding | Status | What was done |
|---|---|---|
| F01/F02 package fixture | Reproduced here, **resolved by deciding the contract** | The format promises canonical content, not compressed bytes, which depend on the zlib build (zlib-ng here, classic zlib on the author's PC). `test_spt_package_contract.py` checks names, order, member headers, CRCs, sizes and uncompressed bytes against the original release file; checks that writing is deterministic and that a second rewrite changes nothing; checks that readers accept the same members deflated at levels 1, 6 and 9. The exact-bytes check remains and runs wherever the runtime's zlib reproduces the fixture's streams (it is skipped here, with the reason printed, and should run on the PC). The fixture is unchanged. |
| F13 preview/apply mismatch | Reproduced, fixed | A preview returns the template's id, version and content digest; Apply sends it back and the server refuses (409) if the template changed, and the dialog shows a fresh preview. Apply waits for the preview; it never applies something that was not shown. A request that sends no digest is still accepted (the slide-menu layout commands apply the current version and have no preview), and the deck revision check was already there. |
| F14 concurrent template editing | Reproduced, fixed | Saves are one compare-and-swap in the database (`BEGIN IMMEDIATE`): the version the deck was opened from must still be the stored one. A template saved or deleted elsewhere gives a 409 with the current version, writes nothing, and the dialog ticks "Save as a new template" so the work can be kept as a copy. Renames are read-change-write in the same kind of step, so a rename and a save no longer lose each other; two new templates with one name get two ids. Tested with 8 simultaneous writers: one wins. |
| F16 stale search | Reproduced, fixed | Template list requests are numbered; an answer to an older request is dropped, also when the tab was switched meanwhile. |
| F10 metadata search | Reproduced, fixed | User templates keep their card in a `meta` column (added by a one-time migration that fills older rows the first time they are listed). Search and paging (`limit`, `offset`) read cards only; bodies are read when a template is used. Built-ins still come from code. The 12-entry sample cache was already bounded and is unchanged. |
| F11 ribbon accessibility | Reproduced from the code, fixed | The tray's `aria-expanded` and open state now survive resizing; focus inside the tray is kept (or returned to the More button) when groups move; Escape closes the tray from the button as well as from inside it; choosing another ribbon tab closes an open tray instead of leaving it floating, and returns focus to the chosen tab. |
| F17/F18 text measurement | Not touched in this stage | Prompt 1's fixes were not re-audited yet. |
| F12 paired CI | **Partly done** | `python -m applications.spt.release_check` runs the type check, a build-freshness gate (the shipped `dist/js` must equal a fresh compile of the sources, not just match a source record), the Python suites with skips listed, and the Node suite, and records platform, Python, zlib, Node, TypeScript and git state. It exits 1 on any failure. There is no GitHub Actions workflow yet: it cannot be run or checked from here, so none was written. A workflow only needs to call this command. Firefox/WebKit, macOS, DPI scaling and IME coverage are **not** done. The two SLAI collection blockers named in the specification were not touched or investigated. |

Result of `python -m applications.spt.release_check` in the cloud workspace (Linux, Python 3.13.18, zlib-ng 1.3.1, Node 22, headless Chromium; no git history available there): types passed, build freshness passed, Python suites **578 passed, 1 skipped** (the exact-bytes package check, see above), Node browser suite passed. Run once. It has not been run on Windows, macOS, Firefox or WebKit.

Tests added: `test_spt_package_contract.py` (4 run, 1 skipped on this runtime), `test_template_concurrency.py` (11), four browser tests in `test_spt_templates_browser.py` (stale search, stale preview, save conflict, ribbon tray), `test_release_check.py` (3). The four browser tests fail against the previous client and pass now.

## Baseline and integration

SPT `main` at [c1db651](https://github.com/The-Outsider-97/SPT/commit/c1db651b06e5f2c8f69c37deabaeb8226b6b568b486d0ac5bcfb4c28a8dc1a23) already had object editing, picture cropping, grouped operations, effects, motion paths, shared presenter and audience state, and an HTML player. The server held a deck in memory until a manual download. Text editing was limited to standalone text. The existing editor imported newer presentation and shared-client modules absent from SLAI's maintained branch.

The companion work starts at [a6b31a6 on SLAI-v.2.5](https://github.com/The-Outsider-97/SLAI/commit/a6b31a613e05f4c37c5ee5253101f3f0a5d651db). The matching local implementations of the required format and shared client modules supplied the integration baseline. The changes preserve the public `src.utils.spt` facade. The separate SPT checkout supplies the new editor in `applications/spt`. SLAI keeps its original editor folder. The [format specification](https://github.com/The-Outsider-97/SLAI/blob/30066b0aeba0e07c914e640b271a2b1989e0ba6b/src/utils/presentation_formats/README.md) includes the schema, interpolation rules and example API calls.

## Responsibilities and guarantees

| Area | Implementation |
| --- | --- |
| Shape labels | The stage places a temporary editor inside the selected shape's transform. Commit uses the existing text operation on native paragraphs and runs. The shared scene renderer handles text fit, clipping, wrapping, alignment and animated typography. |
| Drop and reuse | The client transforms drag coordinates into slide space. The server validates source bytes, creates thumbnails and deduplicates by SHA-256. A batch publishes the files and referencing objects in one undoable operation. Each deck contains its own media. Removing an unused library record cannot remove a deck asset. |
| Drawing fidelity | The SDRW reader validates the original archive. Its exporter produces vector geometry with slide-axis conversion and an inset for stroke widths. Eligible single-component drawings expose a normalized outline for editing. The source remains intact. |
| Save and recovery | The local server journals committed revisions in SQLite and stores preferences separately. A single writer captures a snapshot under the editor lock and serializes and checks it outside that lock. The server checks session and revision on re-entry. Authorized file replacement uses a same-directory temporary file, synchronization, a last digest check and atomic replacement. |
| Animation | Timeline authoring writes native tracks. Preview, live playback and HTML sampling call the same scene compiler. The offline player applies timestamped command updates. Absolute, with-previous, after-previous and click-based timing remain in one scheduler. |
| Compatibility | The existing 1.0 package gains required feature flags for shape text, verified visual media, vertex geometry, advanced paths and keyframe styles. The reader checks the declaration against the content. The legacy fixture round-tripped in the tested environment. |
| Build | The shared build copies both HTML entry points, includes shared shell sources in the SPT build record and normalizes line endings for hash comparisons. The generated client was rebuilt and the startup drift check returned an empty list. |

### Resource and trust boundaries

- Uploads accepts up to 32 files per drop, 32 MiB per file, 4 MiB for static SVG, and 128 MiB of distinct source bytes per insertion. The local catalog is limited to 5,000 items and 2 GiB of source bytes. Thumbnails load lazily in pages of 48.
- Raster imports decode each frame and limit dimensions, decoded pixels and frame count. SVG is restricted to inert vector elements and attributes. Scripts, external references, stylesheets and entity declarations are rejected. SDRW is decoded by SLAI's native format subsystem. Previews never execute imported scripts.
- Recovery keeps up to ten sessions, each with a manual version and the configured automatic history. The SQLite database is local and unencrypted. Each checkpoint stores the entire portable presentation, so large decks can consume significant disk space. [SQLite's atomic commit design](https://www.sqlite.org/atomiccommit.html) describes journal recovery.
- In-place saving requires an explicit filename and `--autosave-file`. New, opened-through-browser and recovered decks use a separate recovery copy. The external-file digest check detects a change before replacement. It cannot provide an operating-system-wide lock against unrelated writers racing the final replacement. A process failure before the first completed checkpoint can lose recent work.
- Paths accept up to 50 points after the start. Geometry has at most 64 vertices and 128 outline keys per track. Matching IDs and handle topology are required. Chord subdivision and intermediate samples bound crossing checks. They cannot prove that every mathematically possible curve intersection is absent.
- Editor preview requests at most 1,800 frames and reduces sampling density for crowded slides. HTML samples at 30 Hz by default with a cap of 1,800 samples per segment and an overall frame budget. A large export can be rejected. Reduced motion resolves triggered final values. Playback speed and smoothness still depend on the machine, browser and local server.

## Test evidence

Windows, Python 3.12.10, Pillow 11.1.0, jsonschema 4.23.0, Node 24.19.0, TypeScript 5.9.3, Node Playwright 1.64.1 and headless Chrome 158. The runs below overlap. Do not add their totals.

| Scope | Observed result |
| --- | --- |
| Initial local presentation regression suite | 132 passed, 6 skipped, 1 failed. The proofreading integration needed the optional SLAI Writer modules. With the actual modules available the baseline passed 133 with 6 skips. |
| Companion with the earlier editor from SLAI | 84 passed, 3 skipped. |
| Paired repositories with their committed presentation, app and shared-tool suites | 188 passed, 14 skipped. Three Python browser tests lacked Python Playwright and eleven desktop tests require POSIX. |
| Expanded local suite, including the additional presentation regressions and Writer proofing integration | 289 passed, 17 skipped. Four Python browser tests lacked Python Playwright, two required python-pptx, eleven required POSIX. The duplicate-ZIP-member rejection test emitted one expected warning. These additional local suites and Writer files are outside this change. |
| Dedicated SDRW curves, DXF/SVG annotations and migration | 75 passed. |
| Earlier broader run with all spatial-format tests | 957 passed, 25 skipped, 16 failed. Eleven failures involved missing Trimesh and five missing Shapely. The existing Python 3.13 environment could not launch here. Package downloads were unavailable. |
| Full SLAI collection | Interrupted by two import errors in `tests/test_splanner.py` and `tests/test_vqc_trainer.py`. The missing modules were `applications.splanner.app` and `train_vqc`. No changes were made to those subsystems. |
| SPT and shared TypeScript checks, build and launch | Passed. The command-line launcher opened the example and returned HTTP 200 for the editor and authenticated deck request. |
| Node Playwright with Chrome | Passed authoring, motion, drop, restart, live two-window playback and standalone HTML workflows. |
| SLAI GitHub Actions | Three workflows reported failure on companion commit `30066b0`. The 17 jobs exposed no executed steps. Sampled job logs were unavailable. The local results do not establish a passing remote build. |

The browser check exercises Unicode entry, commit and cancellation, zoomed single and multi-file drops, an invalid image, undo, search and list view, deduplication, download, later-session reuse, and recovery after restarting the server. It edits rotation, color and vertices, scrubs the midpoint, moves, duplicates and deletes keys, and drags a cubic path handle. It compares presenter and audience output at the final state, checks speaker notes stay private, blanks the audience display and plays the exported HTML offline. File drops use a browser DataTransfer populated with real file bytes. A separate process exits during an uncommitted database write in the recovery test.

The example contains nine simultaneous tracks, editable shape text, embedded SVG and native SDRW and a separate smooth path. Its compressed source file has SHA-256 `cf52e499240a6a721a4ccbceadc2f7126a3701134969df0842e319ad8a6e9f54`. The binary retrieved from GitHub matched the tested copy.

### Reproduce

Run from the paired SLAI root with the testing dependencies installed. The browser test requires Chrome and a resolvable Node `playwright` package. Set `SPT_BROWSER` to an installed Playwright channel if needed.

```powershell
Push-Location applications/spt
npm.cmd run typecheck
npm.cmd run build
Pop-Location
tsc -p applications/tools/tsconfig.json
python -m pytest -q tests/presentation_formats applications/tools/tests applications/spt/tests -rs
python -m pytest -q tests/spatial_formats/test_sdrw_curves.py tests/spatial_formats/test_sdrw_dxf_svg_annotations.py tests/spatial_formats/test_sdrw_v02_model_migration.py
python -m applications.spt.tests.browser
python -m applications.spt.tests.benchmark
```

### Measurements

The identical motion workload used 60 shapes, 180 tracks, six legs per shape and 180 timestamps over three seconds. Each trial timed only native scene compilation. The baseline used the matching pre-change local format modules required by SPT. A fresh copy of the older SLAI branch alone could not run this workload.

| Workload | Observed result |
| --- | --- |
| Initial compiler, ms per scene | 1.820, 1.818, 1.782. Median 1.818. |
| Updated compiler, ms per scene | 1.584, 1.600, 1.562. Median 1.584. |
| Nine-property example, ms per scene | 0.588, 0.591, 0.577. Median 0.588. |
| Register 500 distinct small SVG assets locally | 2.148 seconds total. |
| Read 500 catalog records | Median 2.697 ms over ten listings. |
| Single-object editor preview in Chrome at 1540 × 1000 | 121 observed transform changes over 2.005 seconds, including the first state. |

The browser sample counts changed transforms at animation callbacks. It does not measure physical display refresh or guarantee 60 FPS for complex scenes, live presentations or exported HTML. Compiler timing excludes network transfer, layout and painting. Absolute times vary with machine load.

## Export and verification limits

- Native SPT retains editable content. Static SVG approximates text layout. PowerPoint receives text, supported shapes and custom outlines, plus SVG for drawings in compatible viewers. WebP and BMP use a PNG representation. Native animation, audio and SDRW editing do not transfer to PowerPoint.
- PowerPoint checks inspected ZIP members, relationships, XML, text and custom geometry. Desktop PowerPoint was not used. PDF and picture exports use the browser's static drawing path. No new visual comparison was performed in Acrobat or PowerPoint.
- Rendering was exercised in Chrome on Windows. Device font availability affects metrics and continuous weight support. The tests do not establish visual equivalence across all browsers and platforms.
- The asset catalog and recovery journal are local to the selected data directory. No cross-device synchronization is provided.

## Changed files

This list covers the initial authoring changes and the Assistant follow-up. Paths are relative to each repository. The generated `dist` files are included so the application can run without a TypeScript toolchain. No files were removed.

### SPT

**Added**

- `dist/js/spt/src/client/recovery.js`
- `dist/js/spt/src/client/review.js`
- `dist/js/spt/src/client/timeline.js`
- `dist/js/spt/src/client/uploads.js`
- `dist/js/spt/src/client/vertices.js`
- `docs/AUTHORING.md`
- `docs/VERIFICATION.md`
- `examples/authoring-motion.spt`
- `examples/courtyard.svg`
- `examples/pavilion.sdrw`
- `review.py`
- `src/client/recovery.ts`
- `src/client/review.ts`
- `src/client/timeline.ts`
- `src/client/uploads.ts`
- `src/client/vertices.ts`
- `tests/benchmark.py`
- `tests/browser.cjs`
- `tests/browser.py`
- `tests/test_review.py`
- `tests/test_workspace.py`
- `workspace.py`

**Modified**

- `README.md`
- `__main__.py`
- `assistant.py`
- `dist/build.json`
- `dist/index.html`
- `dist/js/spt/src/client/assistant.js`
- `dist/js/spt/src/client/main.js`
- `dist/js/spt/src/client/motion.js`
- `dist/js/spt/src/client/path.js`
- `dist/js/spt/src/client/player.js`
- `dist/js/spt/src/client/scene.js`
- `dist/js/spt/src/client/share.js`
- `dist/js/spt/src/client/show.js`
- `dist/js/spt/src/client/stage.js`
- `dist/styles.css`
- `outline.py`
- `server.py`
- `share.py`
- `src/client/assistant.ts`
- `src/client/index.html`
- `src/client/main.ts`
- `src/client/motion.ts`
- `src/client/path.ts`
- `src/client/player.ts`
- `src/client/scene.ts`
- `src/client/share.ts`
- `src/client/show.ts`
- `src/client/stage.ts`
- `src/client/styles.css`
- `src/client/types.ts`

### SLAI

**Added**

- `applications/tools/web/shell.css`
- `applications/tools/web/shell/shell.ts`
- `src/utils/presentation_formats/spt_clipboard.py`
- `src/utils/presentation_formats/spt_effects.py`
- `src/utils/presentation_formats/spt_groups.py`
- `src/utils/presentation_formats/spt_interpolation.py`
- `src/utils/presentation_formats/spt_margins.py`
- `src/utils/presentation_formats/spt_motion.py`
- `src/utils/presentation_formats/spt_paths.py`
- `src/utils/presentation_formats/spt_pptx.py`
- `src/utils/presentation_formats/spt_sound.py`
- `src/utils/presentation_formats/spt_turn.py`
- `src/utils/presentation_formats/spt_visual.py`
- `tests/presentation_formats/test_spt_advanced.py`

**Modified**

- `applications/tools/build/build-static.mjs`
- `applications/tools/build/record-build.mjs`
- `applications/tools/startup.py`
- `applications/tools/tsconfig.json`
- `applications/tools/web/src/api.ts`
- `applications/tools/web/src/ui.ts`
- `applications/tools/web/startup/loader.css`
- `src/utils/presentation_formats/README.md`
- `src/utils/presentation_formats/schemas/spt_1_0.json`
- `src/utils/presentation_formats/spt_animations.py`
- `src/utils/presentation_formats/spt_container.py`
- `src/utils/presentation_formats/spt_document.py`
- `src/utils/presentation_formats/spt_elements.py`
- `src/utils/presentation_formats/spt_embeds.py`
- `src/utils/presentation_formats/spt_interchange.py`
- `src/utils/presentation_formats/spt_operations.py`
- `src/utils/presentation_formats/spt_playback.py`
- `src/utils/presentation_formats/spt_rendering.py`
- `src/utils/presentation_formats/spt_styles.py`
- `src/utils/presentation_formats/spt_timeline.py`
- `src/utils/presentation_formats/spt_transitions.py`
- `src/utils/presentation_formats/spt_validation.py`
- `src/utils/presentation_formats/utils/spt_helpers.py`


## SPT_02 · Stage 2 · advanced styling and the Objects & Layers panel · 16 December 2026

This is the second stage of the SPT_02 prompt (sections 5 and 4.3). Stage 1 (release stability) is reported above. Sections 4.2, 4.4, 6, 7, 8, 9, 10 and 11 are **not done** in this stage. Nothing is committed or pushed.

### What changed

- **One paint and effects model** in `spt_paint.py`, used by the cascade, validation, templates, animation, the SVG exporter and the PPTX exporter. The browser draws the same keys in `paint.ts`, so editor, thumbnails, live show, web page, PNG/PDF pictures and SVG agree.
- **Style keys (all optional):** `fill_paint` (linear, radial, pattern; 2–16 stops with ids, offsets, colours or `@theme` tokens, per-stop opacity), `fill_opacity`, `stroke_opacity`, `stroke_dash`, `stroke_join`, `stroke_cap`, `shadow` (outer or inset), `glow`, `reflection`, `blur`, `blend`, and for pictures `adjust` (brightness, contrast, saturation, grayscale) and `mask` (ellipse, rounded, diamond, triangle, hexagon). Picture changes are non-destructive: the stored image never changes.
- **Cascade rule:** a level that sets `fill` or `fill_paint` replaces the inherited one of the other kind, so a template gradient can be overridden by a plain colour and back. Theme tokens work inside stops. Template scaling scales gradient radii, shadow offsets and blurs.
- **Animation:** the numeric style values join the existing interpolation table; `paint` interpolates stop by stop (matched by stop id) and switches at the midpoint when the two paints cannot be matched (different type, stop ids or pattern). An animated `fill_color` wins over a gradient while it plays.
- **Inspector:** a Style panel (fill type, angle, centre and radius, pattern, stop list with Add and Remove, opacities, dash, join, ends, shadow, glow, reflection, blur, blend, picture adjust and shape). Each change is one undo step and applies to every unlocked selected object.
- **Objects & Layers panel** replaces the old Objects list (`layers.ts`): front-first tree, groups with collapse, Shown/Hidden, hide-while-editing (`edit_hidden`; the object still shows in the show, exports and thumbnails), Lock, rename (F2 or double-click), search, multi-select, drag to reorder or into a group, Alt+Arrow to move, bring to front and send to back, Isolate (dims the others while you work), and template artwork listed apart, read-only, with a pointer to Templates.
- **New server operations:** `place_elements` (above or below a target; a group moves as one block; refuses locked objects) and `set_parent` (into or out of a group; a group left with fewer than two members dissolves). Both are undoable like any other operation. `update_element` now keeps the normalised style (stop ids were previously dropped).
- **Compatibility:** all new keys and `edit_hidden` are optional; no schema version change and no new manifest feature. Older readers ignore keys they do not know and draw the plain colour.

### Decision: groups stay one level deep

Nested groups are **not** implemented. Members keep slide coordinates, and clipboard, rotation, connector routing and template extraction all rely on that. The Layers panel says so ("A group cannot go inside another group. Move its objects instead.") and the server refuses it too.

### Compatibility matrix (from `spt_paint.support()`)

| Feature | Screen | SVG | PowerPoint (.pptx) |
|---|---|---|---|
| `fill_paint linear/radial` | native | native | native |
| `fill_paint pattern` | native | native | preset pattern (stripes, dots, grid, checks) |
| `fill_opacity, stroke_opacity` | native | native | native |
| `stroke_dash, stroke_join, stroke_cap` | native | native | native |
| `shadow (outer)` | native | native | native |
| `shadow (inner)` | native | native | native |
| `glow` | native | native | native |
| `reflection` | native | native | native |
| `blur` | native | native | native |
| `adjust` | native | native | brightness, contrast and grayscale; saturation approximate |
| `mask` | native | native | native (picture takes the preset outline) |
| `blend` | native | native | not supported: drawn normal and reported |

PowerPoint output is generated to the DrawingML schema and parses as XML; **it was not opened in PowerPoint** here, so how it looks there is unverified. Blend modes and picture saturation are not exported; the exporter reports each as an omitted finding instead of hiding it.

### Results observed (cloud workspace, Python 3.13, headless Chromium)

| Check | Result |
|---|---|
| `python -m applications.spt.release_check` | types, build and Node gates passed; Python gate 619 passed, 1 skipped on clean runs (36 + 5 of them new) |
| **Intermittent failure** | `test_spt_studio.py::test_browser_author_arrange_image_undo_download_and_reopen` failed in about 1 of 4 full runs (and in 1 of 2 release gates): after reopening the saved deck the canvas text read blank. It passes alone and in repeated loops; the cause was **not found**, so it is not shown to be caused by, or independent of, this stage. Treat the gate as flaky until that is resolved. |
| New server and export tests, `applications/spt/tests/test_styling_layers.py` | 36 passed |
| New browser tests, `tests/presentation_formats/test_spt_styling_browser.py` | 5 passed (inspector, picture adjust and mask, Layers reorder/hide/lock/search/group/isolate, template art, thumbnails, show and web export) |
| `tsc --noEmit`, `npm run build` | clean |

The old `#objects` list was replaced, so three existing browser tests in `test_spt_studio.py` now select through the Layers panel; they pass.

### Not done or not checked

- Picture fills inside shapes (needs the asset-reference lifecycle).
- Nested groups (decision above).
- PPTX saturation and blend; PPTX never opened in PowerPoint.
- A keyframe-editor list for the new properties: they animate through the existing track model and playback, but the key tools' property picker was not extended or checked.
- Only Chromium was exercised; no Windows, Firefox or WebKit run.
- Layers panel is tested with a few dozen objects, not with a large slide.

### Example deck

`examples/styling-and-layers.spt` (rebuild with `python -m applications.spt.examples.make_styling_layers_demo`): gradients and patterns; strokes and effects; a stack with a group, a locked backdrop and a hide-while-editing guide for the Layers panel.

### Files in this stage

`src/utils/presentation_formats/`: new `spt_paint.py`, `spt_layers.py`; edited `spt_styles.py`, `spt_elements.py`, `spt_rendering.py`, `spt_interpolation.py`, `spt_animations.py`, `spt_templates.py`, `spt_interchange.py`, `spt_pptx.py`, `spt_operations.py`. SPT: new `src/client/{paint,styling,layers}.ts`; edited `src/client/{scene,main,types}.ts`, `index.html`, `styles.css`, `share.py`; rebuilt `dist/`; new `tests/test_styling_layers.py`, `examples/make_styling_layers_demo.py`, `examples/styling-and-layers.spt`. Repository tests: new `tests/presentation_formats/test_spt_styling_browser.py`; edited `test_spt_studio.py`, `test_spt_richtext.py`.
