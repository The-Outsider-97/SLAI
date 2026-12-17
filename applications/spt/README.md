# SLAI Presentation

Open, edit and present native `.spt` decks in a local browser. The app runs from `applications/spt` inside SLAI.

[Three-slide example](examples/authoring-motion.spt) · [Form in motion](examples/morph-studio.spt) · [Branching review](examples/courtyard-review.spt)

Template examples: [Corporate Azure](examples/template-corporate-azure.spt) · [Creative Studio](examples/template-creative-studio.spt) · [Executive Red](examples/template-executive-red.spt) · [Organic Earth](examples/template-organic-earth.spt) · [Architectural Minimal](examples/template-architectural-minimal.spt) · [Made by a user: Harbour Studio](examples/template-user-made-harbour-studio.spt) (its template, as an editable file: [harbour-studio.template.spt](examples/harbour-studio.template.spt))

### Home, unfinished-work recovery and one motion model

- **Home** opens first: recovered work (preview, compare, recover), favorites (pin, sort) and the latest presentations, with New blank, Templates, multi-file Open and search. It never closes a deck or interrupts autosave.
- **Drafts**: text being typed, panel fields, an unfinished drag and a typed key value are kept on disk and come back as one undoable edit.
- **One animation model**: the Path row in the Keyframe Timeline and Motion Path edit the same tracks, with a fixed order (object, keys, then path), exact **Path → keys** and a checked **Keys → path**.

Details, the loss window and verification are in [docs/AUTHORING.md](docs/AUTHORING.md) and [docs/VERIFICATION.md](docs/VERIFICATION.md). 

### Guides, snapping and multiple presentations

Use the [paired setup instructions](docs/AUTHORING.md#run-the-paired-application) with [SLAI #129](https://github.com/The-Outsider-97/SLAI/pull/129). The separate SPT editor needs that native guide and clipboard support.

Open several decks from **Menu → Open**. Add guides in **View**, snap a shape into place, then copy selected objects or linked slides to another tab. Enable startup restoration in **Menu → Autosave**. Each tab keeps its own history, review results and presentation session.

[Workspace guide](docs/AUTHORING.md#work-across-presentations) · [Guides and snapping](docs/AUTHORING.md#guides-and-snapping) · [Tests, measurements and changed files](docs/VERIFICATION.md#guides-and-multiple-presentations)

### Templates and layouts

The left panel has two tabs, **Slides** and **Templates**. Templates holds **Blank**, five built-in designs (Corporate Azure, Creative Studio, Executive Red, Organic Earth, Architectural Minimal) and **My templates**. Each has ten layouts: title, section divider, title and content, two columns, text and image, full image, data and diagram, summary, closing and blank. They are drawn from native shapes and text, not pictures, so they stay sharp and editable.

- **New presentation** opens a deck from the template in a new tab, on its title layout.
- **Apply to deck…** shows a preview and lets you choose the whole deck or colours and fonts only. Words, pictures, notes, links, animations and object ids stay, and anything that cannot be placed is reported. One Undo takes it back.
- Choose a layout, then **Apply to this slide**, **Add new slide**, or (after Ctrl/Shift-clicking several slides) **Apply to N selected slides**. **Design → Layout ▾** changes the layout of the current slide, and **Reset slide** puts its placeholders back.
- Placeholders are ordinary objects: type into them, format them, move them. An empty one shows a prompt on the editing surface only, never in a show, a picture or an export. Enter on an empty picture frame asks for a picture. Dropping or inserting a picture over an empty frame fills it.
- A slide's role (title, section and so on) belongs to the slide and survives duplicate, copy and reorder. Change it from the slide's menu or by changing its layout.
- **Save as template…** keeps the open deck's design (or the selected slides') under **My templates**. From the template's **⋯** menu you can edit it (the deck opens as a Master slide plus one slide per layout), duplicate, rename, export and delete it. Built-in templates cannot be changed: editing one makes a copy. **Import…** reads an exported template, any `.spt`, or template JSON.
- A saved `.spt` is self-contained. Changing or deleting a template never alters decks already made from it. When a newer version of a template is available the button reads **Update this deck…**, and customised placeholder positions are kept.

The ribbon is one compact row per group on every tab and at every window width. When a window is too narrow, labels collapse to icons first, then trailing groups move into **More ▾**. In **View**, **Guides ▾** holds add horizontal, add vertical, manage, delete selected and clear; **Snap to guides** stays with snapping. Agents see a slide's template, role and placeholders: the outline agent uses the template's content layout and fills its placeholders, and the review agent flags unfilled ones.

Limits: no gradients; PowerPoint export draws template art as shapes on each slide rather than as PowerPoint masters; groups are not kept inside a template; template art cannot be animated or selected on an ordinary slide (edit it in the template). Format details: [Templates](../../src/utils/presentation_formats/README.md#templates).

### Text, keys, shapes and Data

- **Text**: bold, italic, underline, colour, size, super and subscript, lists, alignment, spacing, links and Find/Replace, on the slide itself.
- **Keys**: select several, move, copy, reverse, per-segment curves, loop, presets.
- **Shapes**: a gallery of parametric shapes with settings and handles.
- **Data tab**: charts (column, bar, line, area, pie, donut, scatter, radar, heatmap), tables with merged cells, diagrams (hierarchy, process, timeline, cycle, pyramid, matrix, relationship) and connectors that follow the objects they join. Import CSV, TSV, JSON, YAML or Excel. Each has a text description, and a chart can be read as a table.

Try the [Stage 2 tour](examples/stage2-demo.spt) or the 20-slide [Shakespeare talk](examples/shakespeare.spt). Data from a file is a snapshot: choose the file again to refresh it. Details, limits and measurements: [docs/VERIFICATION.md](docs/VERIFICATION.md).

### Morph objects, editable text and slides

Try [Form in motion](examples/morph-studio.spt). Select two objects and choose **Home → Morph to object**. Chain builds in **Motion**, or duplicate a slide and choose **Transition → Morph**. Use **Morph pairs** for explicit links, uncertain suggestions, exclusions and previews. Native decks keep the original objects and their usual undo and recovery behavior. Use HTML for portable playback. PowerPoint export substitutes Fade for the slide transition and leaves out object morphs.

Run from the SLAI root.

```powershell
python -m applications.spt applications/spt/examples/authoring-motion.spt
```

For the earlier branching review, use the built-in demo.

```powershell
python -m applications.spt --demo
```

Use `python -m applications.spt` for a blank deck, or `python -m applications.spt "C:\Projects\review.spt"` to open a file. The editor uses SLAI's shared local server and `jsonschema`. Install Pillow for raster import, thumbnails and conversions. The browser assets ship with the checkout.

The Assistant tab uses SLAI agents, so start SPT with SLAI’s own Python environment, from the SLAI folder:

```powershell
venv\Scripts\python.exe -m applications.spt
```

Editing and presenting do not require a live agent. Use the same Python environment as SLAI for agent features.

| Option | What it does |
|---|---|
| `--autosave-file` | Authorize in-place saving to the named existing .spt file. The default destination is a local recovery copy. |
| `--check` | Reports whether Python, `jsonschema`, SLAI and the built web client are in place and loads each agent SPT uses, then stops. |
| `--build` | Rebuilds the web client from `src/client` first. Needs Node.js and TypeScript. |
| `--port` | SPT uses 8772, or a free port if that one is busy. |
| `--data-dir`, `--no-browser` | The same as in other SLAI applications. |

### Styling and layers (SPT_02 stage 2)

- **Style panel** in the inspector: gradients (linear, radial), patterns, per-stop colour and opacity, fill and stroke opacity, dash, join and ends, shadow (outer or inner), glow, reflection, blur, blend, and for pictures brightness, contrast, colour, grayscale and a shape mask. Pictures are never altered; the look is stored as style.
- **Objects & Layers** replaces the Objects list: reorder by dragging (or Alt+Arrow), move into or out of a group, show or hide, hide while editing, lock, rename, search, Isolate, and see template artwork apart. Groups are one level deep by design.
- Everything is drawn from one model, so the editor, thumbnails, live show, web page and SVG agree. PowerPoint export keeps gradients, patterns, dash, shadows, glow, reflection and blur; blend modes and picture saturation are reported as not exported. See `docs/VERIFICATION.md` for the full matrix and what is not done.
- Try `examples/styling-and-layers.spt`.

## The screen

SPT uses SLAI Writer’s layout, built from the shared kit in `applications/tools/web` (see its README).

| Place | What is there |
|---|---|
| Top bar | Menu (New, Open, Save, Share, Print, Present, Settings, shortcuts), Save, Undo, Redo, the slide selector, the presentation tabs (right-click for actions), **Share**, **Present** and the light/dark switch. |
| Ribbon | **Home** (slide, insert, group and stacking actions), **Design** (title, size, background, template layout), **Transition**, **Sound**, **Slide show**, **View** (grid, guides, snapping and margins) and **Assistant** (SLAI agents). |
| Left panel | Two tabs. **Slides**: thumbnails (drag to reorder, Ctrl/Shift-click to pick several, right-click for the slide menu) and the add-slide button. **Templates**: Blank, built-in designs and My templates, with their layouts. |
| Right panel | **Assistant**, **Slide**, **Objects**, **Arrange selection** and **Animation sequence**. |
| Status bar | Uploads, save status and recovery settings, slide number, size, messages, preview, fit and zoom. |

Most fields commit on blur or selection. The timeline has explicit **Set key** and **Apply timing** controls.

## Try a branching review

1. Open the example and choose **Present**. The first slide introduces two courtyard routes.
2. Press **Right** once to reveal **Explore the entrance**. Click the text or use **Tab**, then **Enter**, to visit the hidden entrance detail.
3. Press **Left** to return to the overview with its link already revealed. Press **Right** to reach the decision slide. Linear playback skips the hidden detail.
4. Choose **Open audience window** and move that window to the audience display. The presenter sees notes and cue counts. The audience sees the current slide. Use **B** for a black screen and **Esc** to end the show.

The same native file can be opened through **Menu → Open**. [Download the courtyard review](examples/courtyard-review.spt)

## Authoring controls

| Task | In the editor |
|---|---|
| Structure a deck | Drag a thumbnail up or down to move its slide. Right-click it for **Cut**, **Copy**, **Copy its contents**, **Paste**, **Duplicate**, **Rename…**, **Hide** and **Delete**. Deleting a slide also removes links that pointed to it; Undo restores both. A hidden slide is still reachable through a link or the presenter’s slide picker. |
| Move content between slides | Select objects and use Ctrl+C, Ctrl+X and Ctrl+V, or the right-click menu on the slide. **Copy its contents** takes everything on a slide at once. Pasted objects bring their pictures and effects, also into another deck opened afterwards. |
| Set the canvas | Open the **Design** tab to rename the deck and set width and height in points. Resizing keeps object coordinates and sizes. |
| Compose a slide | Insert text, a rectangle, ellipse, triangle, or a PNG, JPEG, GIF, WebP, BMP, static SVG or SDRW drawing. Add a description when inserting an image. Set text size, object color, names and alt text in the **Objects** panel, and the slide background on the **Design** tab. |
| Resize and position | Drag an object to move it and drag a square handle to resize it. Pictures keep their proportions; **Shift** frees them (and locks them for other objects). **Alt** ignores the grid and snap lines. X, Y, width and height can also be typed. Arrow keys move the selection by 1 point, or 10 with Shift. |
| Turn an object | Select an object, several objects or a group and drag the round handle above them (below, when the top is off the slide). The object turns about its middle, a selection about the middle of the whole selection. The angle shows while you drag; **Shift** turns in steps of 15°, and 0°, 90°, 180° and 270° pull a little (**Alt** is exact). You can also type the angle in **Rotation (°)** in the Objects panel. Alignment treats a turned object by the space it covers. |
| Arrange a selection | Shift-click objects, drag a box around them from an empty part of the slide, or use the multiple-selection list. Align a single object to the slide, align several to their combined bounds, or distribute three or more with equal gaps. Alignment works on unlocked, axis-aligned, unscaled top-level objects; a group moves as one. |
| Group objects | Select two or more and press **Ctrl+G**, **Group** on the Home tab, or **Group** in the right-click menu. A click selects the whole group, which moves, resizes from its corners, copies and aligns as one. Double-click to work on one member. **Ctrl+Shift+G** or **Ungroup** separates them. A new effect goes to every member; spin and grow turn each member around its own centre. Grouping a group with another object makes one group. |
| Move several objects at once | Select them, or their group, and choose **Motion path**: they travel the same route at the same time. For effects or different routes, tick **Same time as the one above** in **Animation sequence**. |
| Snap lines | In **View**, enable snapping and choose targets in **Snap settings**. Drag near a slide edge, center, margin, guide, object edge, vertex or matching gap. Use **Alt** for free placement. |
| Custom guides | Select **All slides** or **This slide** and add a horizontal or vertical guide. Shift-select lines to drag together. **Manage guides** edits precise positions, names, colors, scope, visibility, snapping and locks. |
| Switch decks | Use **Menu > Open**, drop files on the tab strip or press **+**. Right-click for Save As, Rename, Duplicate and close options. Use **Save all** for changed presentations. |
| Margins | On the **View** tab, tick **Show margins**, then type Top, Bottom, Left and Right in points, or drag a dashed line on an empty part of the slide. One set applies to all slides and is saved in the file. Margins never appear in the show or in copies. |
| Add effects | Select one or more objects and open **Animation sequence**. Entrances: appear, fade, fly in from four sides, float, zoom, grow and turn, rotate, spiral, drop, spring, slide in and settle, bounce, wipe, and type letter by letter, word by word or line by line (for a text box, or a shape with text; a cursor follows the typing, and the time suggested fits the words). Emphasis: pulse, heartbeat, grow, shrink, spin, turn a quarter or half, teeter, swing, jelly, tada, jump, shake, flash, dim, change fill color. Exits: the matching ways out, and erase letter by letter or word by word. Choose when each starts, its duration, delay, movement (even, slow start or end, overshoot, wind up, bounce, spring) and how many times it repeats; reorder, retime or remove it. **Preview effects** plays them on the editing slide. |
| Choose a transition | On the **Transition** tab: fade, fade through black, push, cover, uncover, wipe, split, blinds, flip, circle, diamond, clock, dissolve, zoom or spin. **Preview** plays it; **Apply to all slides** copies it to the whole deck. |
| Crop a picture | Select it and choose **Crop** (or double-click it; double-clicking a text edits it). Drag the black handles, drag inside to move the cut, then **Done** or Enter. Esc cancels. The whole picture stays in the file, so **Show whole picture** brings it back. |
| Move an object along a path | Select it (or several, or a group) and choose **Motion path**. Its place on the slide is point 1. Drag the object to point 2, then onwards for more points; drag a numbered marker to adjust a point, or drag the dashed route to add a point in the middle of a leg. In the **Motion path** panel each leg has its seconds, how long to **wait** there and its **movement** (even, slow start, slow end, slow start and end, overshoot, wind up, bounce, spring); one box sets every leg. **Route** is straight or a smooth curve through the points. **Turning** keeps the object's angle, turns it to follow the route (say which side is its front), or sets an angle at each point. **Repeat** runs the path several times and **Come back the same way** adds the return trip. Choose how the path starts and its delay, then **Preview** and **Done**. |
| Add sound | **Sound** tab: background music for the whole show (MP3, WAV, OGG or M4A; volume and repeat), and a sound for when a slide appears. In **Animation sequence**, each effect and path has its own **Sound**. Built-in sounds: click, pop, ding, chime, whoosh, rise, drum roll and applause. With an audience window open, sound plays there. If the browser holds sound back, that window shows **Turn on sound**. |
| Share a copy | **Share** offers .spt, PDF (optional password), PowerPoint, a self-playing web page, PNG pictures and a text outline, each listing what it does not keep. Download it, or choose where to save it. Where the browser supports it, **Send with Windows share…** passes the file on. **Print…** prints one slide per page. |
| Add a branch | Select an object and set **Link to slide**. Links use slide IDs and survive reordering. |
| Present | **Present** or **F5** starts at the first visible slide, **From this slide** or **Shift+F5** at the current one. **Reduce motion** keeps the order of reveals. |
| Add a text box | **Text** on the Home tab, **Text box** in the right-click menu of the slide on the canvas (it lands where you clicked) or **Text box** in the right-click menu of a slide in the left panel. Type straight away: the box grows downward to show everything you type. A box left empty is removed again. |
| Edit text on the slide | Double-click a text box or a shape, or select it and press Enter or F2, or use **Edit text**, and type in the box itself. Enter starts a paragraph; Escape or a click outside keeps what you typed. The Objects panel still has the same words and controls typography, padding, overflow and **Resize**. **Grow with text** (the default for new text boxes) keeps the height equal to the text, also when the width, font size or words change from the panel; choose **Keep size** for a box with a height of its own. |
| Drop and reuse artwork | Drop files onto the slide or into **Uploads** on the status bar. Search, preview, name and reuse files across presentations. |
| Animate properties | Select one object, choose **Motion**, move the playhead and set a key. Enable **Edit keyframes** to record gestures. Use **Vertices** for compatible outlines and **Motion path** to draw a route. |
| Save and recover an edit | Ctrl/Cmd+S saves to the authorized file or downloads a deck. The save indicator identifies the destination. Open **Menu > Recover presentation** to inspect previous sessions. |

A deck that uses custom guides, the newer transitions, the movement effects, motion paths, the bounce, spring and overshoot movements, typing effects, text boxes that grow with their words, cropping or sound records that in the file, so an older SPT says it cannot open it rather than showing it wrongly. Decks without them are written as before.

## The Assistant

Choose **Whole deck**, **Current slide** or **Selected objects**. **Run all checks** combines the three reviews below. Each section reports its own results, including missing providers, skipped passages and limits. **Share → Review deck** starts a whole-deck review without creating or sending a copy.

| Control | What it does |
| --- | --- |
| **Slide checks** | SPT flags placeholder or repeated titles, empty slides, skipped slides, placeholder text, objects absent from the reading order, and visual descriptions that are missing, generic or file names. These local checks work without an agent. |
| **Spelling and grammar** | Reviews titles, text boxes, shape labels, image descriptions, table text, chart categories, series names and speaker notes. The report lists the providers that ran. Follow a finding to its object, choose corrections and apply the batch in one undo step. |
| **Privacy check** | The Privacy Agent checks text, including hidden content in scope. It also examines object names, comments, equation sources and source file names. The report shows locations, categories and available severity levels. It omits matching excerpts. Pictures, embedded file contents and arbitrary package metadata remain outside the check. A clean result cannot guarantee privacy. |
| **Slides from a document** | The Reader Agent reads Word, PDF, Markdown, plain text or HTML. Preview headings, body text and notes. Select which slides to insert after the current slide. The preview flags partial extraction and the 60-slide cap. A scanned PDF may have no extractable text. |
| **Agent changes** | The Provenance Agent verifies the local ledger and shows up to 50 entries for this deck. Entries include revisions, import details or correction counts and providers. The app distinguishes ledger failure from failure to mirror an entry into SLAI's provenance store. |
| **Agent status** | Lists detected modules and reports recorded operations, failure counts and mean duration for up to 200 recent calls in the server session. Use `python -m applications.spt --check` to test loading. |

English uses SLAI Writer's checking layer when installed. Without Writer, SPT calls SLAI's English spell checker and grammar processor directly. That path offers candidates for lowercase words and localized grammar corrections. Dutch rules require Writer. Dutch spelling also needs a usable word list in SLAI's language library or Writer's default `dictionaries/nl.txt`.

Agents load on demand and run locally. SPT stores the audit ledger as `agent_changes.jsonl` in the presentation data folder. The Provenance Agent can also mirror entries in `data/provenance/provenance_store.json`. Imports include source file names and digests. Corrections omit the original and replacement text from the audit payload.

### Other agent capabilities

| Left out | Reason |
|---|---|
| Rewrite, summarise, translate (Language Agent’s LANTRA model) | Tried on checkpoint `lantra_20261013T231832Z` on CPU: it returned fragments such as “the air air”. Worth another look after more training. |
| Safety Agent | In a trial without its security model it allowed an obvious phishing address, so a “safe” result would mislead. |
| Knowledge Agent | Its search index accepts public documents only. |

Speaker notes are part of the saved file. The audience window omits them from its frame response and screen. Both windows run under the same local user session. Rich runs and paragraphs remain native data. The plain-text editor preserves formatting on unchanged text around an edit. Tables have a basic display view. SDRW uses the native vector renderer. Unsupported visual objects, including charts and 3D model embeds, receive a labeled placeholder.

## Comparison with Microsoft PowerPoint

The comparison uses this editor and player on SLAI v2.5 and Microsoft’s documentation for PowerPoint for Microsoft 365 on Windows. The rows describe individual tasks. They make no claim about completion time, user preference, or visual equivalence between applications.

| Workflow | SPT on SLAI v2.5 | PowerPoint for Microsoft 365 |
|---|---|---|
| Arrange a design review | Thumbnails, object list, numerical coordinates, an adjustable grid, box selection, grouping, scoped custom guides, object and geometry snapping, margins, stacking order, alignment and equal gaps. | Supports multi-object alignment and distribution, visible gridlines, fixed guides and smart guides while dragging. [Microsoft guide](https://support.microsoft.com/en-us/powerpoint/training/guides-for-arranging-things-on-a-slide) |
| Reveal content in stages | 50 entrance, emphasis and exit effects and multi-point motion paths (curved, turning, repeating), with trigger, delay, duration, movement, repeat, order, sound and an in-editor preview. 16 slide transitions, including Morph. | Supports click, with-previous and after-previous starts, timing and order, with a broader library of entrance, exit, motion and emphasis effects. [Microsoft guide](https://support.microsoft.com/en-us/powerpoint/training/animate-text-or-objects) |
| Transform objects | Same-slide shape and text tracks, cross-slide pairs, arc anchors, sparse deformation keys and explicit fallback diagnostics. | [Microsoft documents](https://support.microsoft.com/en-us/powerpoint/morph-transition-tips-and-tricks) object, word and character transitions, including named object matching. |
| Take a question or detour | Text or shapes can link to a specific slide, including a hidden detail. Back restores the actual branch point and previous cue state. Actions are declarative internal destinations. | Action buttons can target specific slides, other presentations or web pages, among other actions. [Microsoft guide](https://support.microsoft.com/en-us/powerpoint/add-commands-to-your-presentation-with-action-buttons) |
| Deliver on two displays | Synchronized local presenter and audience windows, private on-screen notes, slide and cue count, pause, blank, slide picker and keyboard-accessible links. | Presenter View provides private notes, current and next-slide previews, and a slide navigator. Windows slideshow shortcuts include next, previous, black screen and End Show. [Presenter View](https://support.microsoft.com/en-gb/powerpoint/training/use-presenter-view-in-powerpoint) · [Keyboard controls](https://support.microsoft.com/en-us/accessibility/powerpoint/use-keyboard-shortcuts-to-deliver-powerpoint-presentations) |
| Exchange or jointly edit a file | Editable native `.spt`, and copies as PDF, PowerPoint, web page, pictures and text. The PowerPoint copy keeps text, shapes, pictures, notes, links and most transitions; it leaves out animations, motion paths and sound. PPTX import and live co-authoring are open gaps. | Uses `.pptx`, supports PDF and other export formats, and supports concurrent editing of files stored on OneDrive or SharePoint. [Supported formats](https://support.microsoft.com/en-us/powerpoint/file-formats-that-are-supported-in-powerpoint) · [Co-authoring](https://support.microsoft.com/en-us/powerpoint/work-together-on-powerpoint-presentations) |

Use SPT when the deliverable is an editable SLAI presentation with native objects, ordered interactions and agent-readable structure. A recipient can be sent an editable PowerPoint copy, without the animations and sound; changes made there do not come back into the `.spt` file.

## Format and tests

The presentation facade exposes the same edit operations and a clock-injectable `start_show()` session to Python callers. Playback and navigation leave the saved document revision untouched. [Native SPT API and package contract](https://github.com/The-Outsider-97/SLAI/blob/30066b0aeba0e07c914e640b271a2b1989e0ba6b/src/utils/presentation_formats/README.md)

Run `python -m pytest -q tests/presentation_formats applications/tools/tests/test_server.py`. The two-screen and editor workflow tests use Playwright and Chromium when available. They exercise the HTTP launch surface, downloadable native bytes, cue navigation and audience rendering. The fixed legacy fixture was written by the original SPT implementation on release commit `03b54343b802b33407d0a7a2e67e34c3881fb4eb`.

### Authoring update verification

The checks for the latest changes are listed at the end of this file under Verification.

### Earlier verification before this update

Checked after turning objects with the mouse and the richer motion paths and effects were added.

| Where and command | Result |
|---|---|
| Linux VM on the author's Windows PC: `python -m pytest -q -c /dev/null --rootdir=tests/presentation_formats --confcutdir=tests/presentation_formats tests/presentation_formats` | 135 passed, 4 browser workflows skipped (Playwright is not installed there). |
| Same machine: `applications/tools/tests/test_server.py`, and `tsc -p tsconfig.json` in `applications/spt` and `applications/tools` | 20 passed, no type errors. |
| Separate Linux workspace, Python 3.13.18, headless Chromium: `tests/presentation_formats` | 138 passed, 1 failed: the byte-for-byte legacy fixture, whose compressed bytes differ with that machine’s zlib. It passes on the author’s PC. |
| Same workspace, headless Chromium: turning one object and a group, a curved turning repeating path with its own movement per leg, adding a point by dragging the route, effects with movement and repeat, and again grouping, snap lines, margins, crop, sound, sharing and presenting | Worked. |

These earlier results covered Linux. See the current report for Windows coverage.

## Verification

Checked after the text box, typing effects and review fixes (13 Dec 2026).

| Where and command | Result |
|---|---|
| Linux VM on the author's Windows PC, Python 3.10: `python -m pytest -q tests/presentation_formats applications/spt/tests applications/tools/tests/test_server.py`, and `tsc -p tsconfig.json` in `applications/spt` | 295 passed, 4 browser workflows skipped (Playwright is not installed there). No type errors. |
| Separate Linux workspace, Python 3.13, headless Chromium: the same tests | 298 passed, 1 failed: the byte-for-byte legacy fixture, whose compressed bytes differ with that machine's zlib. It passes on the author's PC. |
| Same workspace, headless Chromium: adding a text box from the ribbon, the slide right-click menu and the slide-list menu; typing on the slide; the box growing and shrinking with its text; one undo step per edit; typing and erasing effects with preview; shapes with text; rotated boxes; then the earlier walkthroughs again (grouping, snapping, motion paths, crop, sound, sharing, presenting) | Worked, no console errors. |

Checked after templates, layouts and the one-row ribbon (14 Dec 2026).

| Where and command | Result |
|---|---|
| Separate Linux workspace, Python 3.13, headless Chromium: `python -m pytest -q tests/presentation_formats applications/spt/tests applications/tools/tests/test_server.py`, with `tsc -p tsconfig.json` in `applications/spt` and `applications/tools` | 379 passed, 1 failed: the byte-for-byte legacy fixture (that machine's zlib; it passed on the author's PC before). No type errors. |
| Same workspace: `python -m applications.spt.tests.benchmark_workspace` (Node Playwright: guides through the new menu, tabs, snapping, restart) | Passed, five times in a row after one test step was made to retry a click that Chromium swallowed after a synthetic drag. |
| New: `tests/presentation_formats/test_spt_templates.py` (32 test functions) and `test_spt_templates_browser.py` (11 test functions, 14 cases) | Library of 6 templates by 10 layouts, validation, title awareness, placeholders, non-destructive apply with undo, upgrades, My templates, import and export, clipboard, exports, agents and several open decks; Templates tab, apply dialog, save, editing mode, typing in a placeholder, picture frames, one-row ribbon at 1440, 1100, 820 and 560 px, the Guides menu and dark mode. |
| Timing in that workspace | The six built-in templates build in about 40 ms; a new deck from a template about 100 ms; applying a template to a 100-slide deck about 30 ms and its undo about 4 ms; sixty layout thumbnail scenes about 115 ms (the editor draws and caches them as the list scrolls into view). |

Checked after the core authoring stage: unified motion, drafts and Home (15 Dec 2026).

| Where and command | Result |
|---|---|
| Separate Linux workspace, Python 3.13, headless Chromium: `python -m pytest -q tests/presentation_formats applications/spt/tests applications/tools/tests/test_server.py`, with `tsc -p tsconfig.json` | 423 passed, 1 failed: the byte-for-byte legacy fixture (zlib on that machine; passes on the author's PC). |
| Same workspace: `benchmark_workspace.py`, `browser.py` and `benchmark_drafts.py` | Passed. A draft write is acknowledged from disk in a median 0.56 ms. |
| New tests: `test_spt_motion_unified.py` (19), `test_spt_motion_unified_browser.py` (4), `test_spt_recovery_home.py` (15), `test_spt_recovery_home_browser.py` (6) | See [docs/VERIFICATION.md](docs/VERIFICATION.md) for what each covers and for the known limits. |

Not run: the editor in a Windows browser and the PC's Python 3.10 VM with browser tests.

Screenshots: [examples/screenshots](examples/screenshots). Not run: the editor in a Windows browser, browser zoom other than 100%, and Windows display scaling.

The older Node suites `applications/spt/tests/browser.py` and `browser.cjs` ran in the latest check and passed.

## Release check

`python -m applications.spt.release_check` (add `--quick` to leave out the browser suites, `--json report.json` to keep the report) runs the type check, confirms `dist/` is a fresh compile of the sources, runs the Python suites with their skips listed, and runs the Node suite. It prints the platform, Python, zlib, Node and TypeScript versions it ran on, because a result from one machine is not a result for another. It exits 1 if any gate failed. The package contract is canonical content; the exact compressed bytes of the original release file are checked wherever the runtime's zlib reproduces them.
