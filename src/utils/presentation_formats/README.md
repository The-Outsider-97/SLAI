# SPT 1.0

SPT (`.spt`, `application/vnd.slai.spt+zip`) is SLAI's editable native
presentation format. It complements SLDC, SDRW and SGEO; it does not replace
the protected SLDC communication journal or duplicate the native document and
geometry engines.

## Security and package contract

- `mimetype` is the first uncompressed ZIP member.
- `manifest.json` inventories every other member by path, byte length and SHA-256.
- `presentation.json` stores document metadata; slides are independently
  addressed as `slides/<uuid>.json`; assets are content addressed.
- Package paths, member count, compressed/unpacked size, duplicate members,
  JSON duplicate keys, finite numbers, references and semantic invariants are
  validated before a document is exposed.
- Slide actions contain an internal slide UUID. Opening a deck leaves them inert.
  The presenter activates them explicitly. External resources and executable
  actions are outside the format.
- Deterministic canonical JSON and ZIP metadata make unencrypted packages
  byte-identical for identical content. Encryption/signatures are intentionally
  delegated to maintained SLDC/communication facilities.

## Minimal API

```python
from src.utils.spt import SPTDocument

deck = SPTDocument.new("Design review")
slide_id = deck.query_slides()[0]["id"]
deck.add_text(slide_id, "Evidence-backed result", {"x": 80, "y": 70, "width": 800, "height": 80})
deck.validate().raise_for_errors()
deck.save("design-review.spt")
```

`apply()` is the single transactional edit path. A batch validates on a working
copy, commits once, increments the semantic revision once and returns changed
IDs. Stale expected revisions fail. Undo/redo also create new semantic
revisions. `SPTService` requires host authorization for read/edit/present/export.

## Interactive editing and playback

The editor is a separate application: clone [The-Outsider-97/SPT](https://github.com/The-Outsider-97/SPT) into `applications/spt` and launch its three-slide
example with `python -m applications.spt --demo`.
The guide covers visual editing, speaker notes, branching and the feature comparison with Microsoft PowerPoint. [Editor guide](https://github.com/The-Outsider-97/SPT#readme)

```python
detail = deck.add_slide("Entrance detail")
link = deck.add_text(slide_id, "Explore the entrance", {"x": 80, "y": 260, "width": 360, "height": 50})
deck.apply([
    {"op": "update_slide", "slide_id": detail, "updates": {"hidden": True}},
    {"op": "set_slide_link", "element_id": link, "target_slide_id": detail},
], expected_revision=deck.revision)
show = deck.start_show(reduced_motion=True)
show.control("activate", target=link)
assert show.frame()["slide_id"] == detail
show.control("back")
```

`slide_details()` returns detached authored objects. `compile_slide(authored=True)`
returns the editing view. `start_show()` binds navigation to a document revision.
A show can advance a cue, jump, activate a visible link, go back, pause, or blank.
The history retains the most recent 1,024 slide visits. Presenter frames include
speaker notes. Audience frames omit notes. The controller accepts a monotonic
clock for reproducible playback tests.

For equal animation orders, array order breaks ties. Each on-click cue consumes
one click. A with-previous cue uses the preceding effect’s start, including its
delay. An after-previous cue uses its end. Subsequent replacements on one
property may start on a later click or after the previous cue. A pending
replacement keeps the previous visible state until its start. Reduced motion
applies triggered final values without interpolation.

The manifest declares `slide-links` for internal slide actions and
`ordered-builds` for successive replacements on the same object property.
Existing decks that use neither keep their original native encoding. Earlier
readers reject unknown required features. New readers validate the declaration
against the authored content.

## Authoring extensions and interoperability

The public entry point remains `src.utils.spt.SPTDocument`. The presentation
editor runs from its own repository, cloned into `applications/spt`. Shared format readers, validation, history and the
animation compiler live here. Install Pillow for raster import and conversion.

### Custom guides and clipboard transfers

SPT stores up to 2,048 custom guides under `extensions.guides` in
`presentation.json`. The four margins keep their own representation.
The writer omits an empty guide set and declares `custom-guides-v1` for a
nonempty set. Readers that check required features reject an unsupported
guide set. The native reader also rejects a missing declaration. The ZIP
profile and part layout remain unchanged.

| Field | Contract |
| --- | --- |
| `id` | Unique within the presentation. 1–96 ASCII letters, digits, underscores or hyphens. Preserve this value on edits. |
| `axis`, `position` | An `x` line is vertical, measured from the left. A `y` line is horizontal, measured from the top. Finite points between zero and the corresponding canvas extent, inclusive. |
| `scope` | `deck` or the UUID of an existing slide. |
| `name`, `color` | Printable name of at most 80 characters and a six-digit RGB value prefixed with `#`. |
| `visible`, `locked`, `snap` | Three independent booleans. Hidden guides do not attract objects. Locks prevent moving, changing orientation or scope, and deleting a line through guide edits. |

```python
from src.utils.spt import SPTDocument

deck = SPTDocument.new("Layout study")
slide = deck.query_slides()[0]["id"]
guide = dict(id="caption", axis="y", position=408.5, scope=slide,
             name="Caption", color="#18725B", visible=True, locked=False, snap=True)
deck.apply([dict(op="set_guides", guides=[*deck.guides, guide])],
           expected_revision=deck.revision)
assert SPTDocument.from_bytes(deck.dumps()).guides == [guide]
```

`guides` returns a defensive copy. The `set_guides` operation validates the
entire list before committing one revision. Commit an unlock before changing
position or scope. A smaller canvas clamps lines to its extents. Deleting a
slide removes its local guides. Duplicating it allocates new local IDs while
keeping deck-wide guides shared. Scenes, presenter frames and rendered exports
omit guides. Session IDs, browser destinations, viewport positions and snap
preferences stay outside the package.

`target.paste(source.copy([first_id, second_id]))` copies slides in their
original order in one undo step. The clipboard allocates all destination
slide and element IDs before remapping group parents, reading order, actions,
effect targets and morph links. Slide-local guides follow their slide. The
destination keeps its own deck-wide layout. Foreign links without a copied
target and incomplete object morphs are dropped. Asset bytes are shared by
digest inside the destination. `source.duplicate()` creates an independent
document identity at revision 1 without a file destination.

For automatically growing text, `apply(..., amend=True)` is limited to measured
height updates for existing text boxes whose `text_fit` is `grow`. It requires
the current revision, undo history and no pending redo. The correction gets a
revision while preserving the previous user edit as a single undo step.

### Package negotiation

Version 1.0.0 keeps the original part layout. The writer derives required
features from the document. The reader checks them against both the supported
set and actual content before exposing a document. Older decks need no migration.
Only using a new feature changes these declarations. Keep the original file
when opening a new deck with a reader that reports an unknown requirement.

| Requirement | Added semantics |
| --- | --- |
| `custom-guides-v1` | Optional authoring lines scoped to the presentation or a slide. |
| `shape-text` | A shape can own the same paragraph and run structures as a text object. |
| `vector-media` | Visual payloads refer to verified media by SHA-256. The package embeds original bytes, including native drawings. |
| `vertex-geometry` | An optional base outline uses normalized coordinates, stable IDs and an explicit open or closed flag. |
| `keyframe-styles` | Property keys, segment easing, relative motion, pivots, colors, typography and compatible geometry. |
| `advanced-path` | Extended path recipes with smoothing, handles, arc-length lookup or reverse travel. |
| `growing-text` | A text box can use `text_fit: grow`: its height follows its text. |
| `text-typing` | A `typing` animation shows a text box's letters, words or lines one after another (track `unit`, `cursor`). |
| `templates-v1` | The deck uses template masters, layouts and placeholders. See [Templates](#templates). |

The [schema](schemas/spt_1_0.json) defines the structural constraints.
`spt_validation`, `spt_elements` and `spt_animations` also check cross-object
references, media types, finite ranges, timing and topology. The manifest
does not contain local catalog paths, timestamps of recovery copies or
autosave preferences. The copy and paste operations preserve shared asset IDs
and remap object and track targets.

### API example

```python
from uuid import uuid4
from src.utils.spt import SPTDocument

deck = SPTDocument.new("Review")
slide = deck.query_slides()[0]["id"]
item = deck.add_shape(slide, dict(x=90, y=60, width=160, height=70),
                      text="Entrance", style={"text_fit": "auto", "fill": "#08785b",
                                              "color": "#ffffff", "padding": 8})
track = dict(id=str(uuid4()), target_id=item, property="rotation", effect="keyframe",
             trigger="absolute", duration=3, pivot=[.5, .5], direction="direct",
             keyframes=[{"offset": 0, "value": 0, "easing": "sine"},
                        {"offset": 1, "value": 360}])
deck.apply([dict(op="set_animation_sequence", slide_id=slide, tracks=[track])],
           expected_revision=deck.revision)
preview = deck.compile_slide(slide, time_seconds=1.5)
assert abs(
    preview["commands"][0]["transform"]["rotation"] - 180) < 1e-8
```

`set_animation_sequence` replaces the slide's complete track list. Read the
current list before editing an existing presentation. Use `set_text` for a
shape or text object, `set_motion_path` for a waypoint recipe and
`add_native_embed(slide, "sdrw", raw, bounds, alt_text=...)` for drawings.
`apply_with_assets` accepts a batch of (bytes, MIME type, filename, rights)
tuples and operations or a callback from asset IDs to operations. Validation
precedes publication of the staged data. A batch produces one undo step.
Callers must still use the host's authorization and scope checks. An internal
asset ID grants no filesystem access.

### Timing and composition

A key contains a normalized offset and a value. Include offsets 0 and 1
with strictly increasing intermediate positions. The easing on a key
controls the outgoing interval. Durations, delays and waits use seconds.
Relative position and rotation are offsets from the authored values. Later
permitted replacement tracks take precedence at their start. Additive numeric
tracks sum contributions. Discrete and structured channels reject addition.
The compiler resolves position, dimensions, scale, rotation, parent transforms
and relative path and effect offsets. Rotation and scale preserve the point
defined by the normalized pivot. The path heading and effect spin add to
the angle. Positive turns are clockwise in the slide's downward Y axis.

- Colors use premultiplied alpha in sRGB or Oklab. Components are clamped
  on conversion back to sRGB. Numeric appearance channels respect their
  own bounds. Back and elastic easing can overshoot positions and angles.
- Font names and boolean styles switch at a key. Font crossfade supplies
  two named text layers and a blend fraction. Weight is numeric. The font
  installed on the rendering host determines the actual available weights.
- An outline contains 2 to 64 ordered vertices, at least three for a closed
  outline. A segment's end vertex can add `cx,cy` for a quadratic control,
  plus `dx,dy` for a cubic. Single-object geometry keys require identical component, closed flag,
  vertex IDs, order and control structure. The validator rejects incompatible
  topology and tests intermediate outlines. Each evaluated morph is checked
  again. This bounded chord approximation can miss very small curve crossings.
- Extended paths keep the authoring recipe beside the ordinary position tracks.
  Smooth paths use centripetal knot spacing. Circular and elliptical legs run
  along half an orbit. Constant distance uses a 128-interval chord table per
  leg before timing is applied. Near-zero segments use guarded denominators.
  The original classic curve and simple position tracks remain available.

### Outputs

SPT retains editable source data and effects. SVG is a static representation
with conversion findings. PowerPoint export writes native text, supported
shapes, custom DrawingML outlines, images, links and notes. Complex drawings
are rendered to SVG for compatible readers. Custom motion and audio stay in
SPT. PDF, pictures and the standalone HTML player belong to the editor. ODP
and PowerPoint import are outside these adapters.

Further reading includes [CSS Color 4](https://www.w3.org/TR/css-color-4/),
[CSS Easing](https://www.w3.org/TR/css-easing-1/), [Yuksel, Schaefer and Keyser
on Catmull–Rom parameterization](https://www.cemyuksel.com/research/catmullrom_param/)
and the Open XML references for [custom geometry](https://learn.microsoft.com/en-us/dotnet/api/documentformat.openxml.drawing.customgeometry)
and [drawing paths](https://learn.microsoft.com/en-us/dotnet/api/documentformat.openxml.drawing.path).

## Shared datasets

`extensions["datasets"]` holds typed tables and their bindings to chart, table and text elements (`spt_datasets.py`).
Bound elements keep materialised values, so a reader that ignores the extension still shows the right content.

Operations: `put_dataset` (with `expected_version` for concurrent edits, `skip_locked` for locked targets),
`duplicate_dataset`, `remove_dataset`, `bind_dataset`, `unbind_dataset`. They run through the same transaction, undo and
validation as every other operation. Calculated columns are a closed set (add, subtract, multiply, divide) with unit
checks; there is no expression language and nothing is evaluated or fetched on open.

## Templates

A template is part of an ordinary `.spt`. There is no template file type and
nothing outside the package is needed to open or show the deck.

| Part | Where it lives | Notes |
| --- | --- | --- |
| Theme | `theme` (`colors`, `fonts`, `text`, `object`) | Colour keys are `background`, `text`, `accent1` to `accent3`, `muted`, `surface`, `dark`. A value of `@name` refers to one. |
| Master | an entry of `masters`, with `template` (`id`, `name`, `version`, `builtin`) and `objects` | Art every layout shares, stored once. Not copied to slides. |
| Layout | an entry of `layouts`: `key`, `role`, `template`, `objects`, `placeholders`, optional `background`, `transition` | `objects` is art drawn above the master. `role` is one of `title`, `section`, `content`, `two-column`, `text-image`, `full-image`, `data`, `summary`, `closing`, `blank`. |
| Placeholder (definition) | `layout.placeholders[]`: `id`, `role`, `name`, `bounds`, `style`, `prompt`, optional `kind: "shape"` | Roles: `title`, `subtitle`, `body`, `body2`, `image`, `author`, `date`. |
| Placeholder (on a slide) | an ordinary element with `placeholder: {id, role}` | Text or an empty picture frame. It can be moved, restyled and linked like any object. |

Master and layout art is drawn as commands with `master: true` and ids
`master:<owner>:<object>`, beneath the slide's own objects. It is not in
`elements`, has no selection and no animation. `{slide_number}` and `{slides}`
in art text are filled in when a slide is drawn. Images in template art are
ordinary `assets` and count toward the same size limits. An asset that no
master or layout uses any more is dropped.

**Role.** A slide's role is `layout.role`, so it follows the slide through
duplicate, copy and paste, reorder and export. Changing the layout changes the
role. A new deck made from a template starts on its title layout, and the
untouched first slide of a deck that has no template becomes the title slide
when a template is applied.

**Style cascade.** theme, then master, then layout, then placeholder style,
then the object's own `style`. An empty placeholder is left out of shows and
every export. The editor asks for it (`prompts`) only to draw the prompt text
and dashed frame on its editing surface.

**Operations.** `apply_template` (`template`, `scope` of `theme`, `layout`,
`all` or `insert`, optional `slide_ids` and `layout`), `set_layout`,
`add_slide` with a layout that has placeholders, `add_placeholder`,
`restore_placeholder`, `use_placeholder` (move a picture into an empty frame),
and `fill_placeholders` (`slide_id`, `fills` by role) for agents. Applying
never deletes words, pictures, notes, links, animation tracks or morph
references, keeps object ids, keeps a placeholder the person moved or resized,
and returns warnings for anything it could not place. Each call is one undo
step. Applying the same template at a higher `template.version` replaces its
master and layouts when no slide uses the old ones and maps slides by layout
`key`. Other templates' layouts stay while a slide uses them.

**Editing a template.** `metadata.template_edit` marks a deck whose first slide
is the Master and whose other slides are the layouts (`source_refs` hold
`{template_master: true}` or `{template_layout: {key, role}}`). Saving reads it
back into a template. This is also the export format of a template. Import
accepts such a file, any `.spt` (its master art and slides' layouts become a
template) or the template JSON.

**Clipboard.** A copied slide carries its layout, master and theme colours.
Pasting into another deck reuses the same template's layout when its `key` is
already there and otherwise installs a copy, filling only missing colours.

**Exports.** PDF, pictures and the web page use the same resolved scene as the
editor. PowerPoint export draws master and layout art as shapes on each slide,
not as PowerPoint masters, and reports shapes it can only approximate.
Gradients are not part of the format; the built-in designs use shapes with
opacity.

The [schema](schemas/spt_1_0.json) leaves `masters` and `layouts` open;
`spt_validation` checks them (`templates`): known layout roles, one id per
placeholder within a layout, well-formed master and layout art, art assets that
exist, and the shape of a master's `template` record. The writer declares
`templates-v1` exactly when a master or layout carries template data.

## Object morphs and slide routes

Decks keep the 1.0 envelope. The manifest requires `object-morph-v1` for a morph track, a Morph transition, additional contours or element lineage. Older readers fail at feature negotiation. Documents lacking these fields keep their former feature set. Store links, normalized arc coordinates, sparse poses and timing. Derived glyphs, samples and correspondence plans are transient.

### Native authoring

```python
from src.utils.spt import SPTDocument

deck = SPTDocument.new("Shape study")
first = deck.query_slides()[0]["id"]
box = dict(x=90, y=140, width=220, height=210)
shape = deck.add_shape(first, box, shape="triangle")
letter = deck.add_text(first, "A", {**box, "x":550}, style={"font_size":150})
track = deck.add_morph(first, shape, letter, duration=1.5, trigger="on-click",
                       options={"path":[0,-80], "text":"character", "space":"oklab"})
second = deck.add_slide("Next")
target = deck.add_shape(second, box, shape="ellipse")
deck.apply([{"op":"set_transition", "slide_id":second,
             "transition":{"kind":"morph", "duration":1.3, "morph":{
                 "automatic":False, "links":[{"from":letter,"to":target}]}}}],
           expected_revision=deck.revision)
state = {"time_seconds":1.5, "event_history":[{"kind":"click","time":0}]}
midpoint = deck.compile_transition(first, second, .5, source_state=state)
deck.save("shape-study.spt")
```

`add_animation` accepts a `property="morph"` track. Its `target_id` is the source UUID and `morph.to` is the destination UUID. Replacement with fill `both` is mandatory. Progress keys start at 0 and end at 1. Use the existing delay, duration, trigger, repeat and segment easing fields. Cue times belong to the timeline. For A → B → C, schedule B after A. Authored order must be acyclic with at most one incoming and one outgoing edge per element. A later edge waits until its predecessor completes. Overlapping clocks can advance while waiting, so sequence dependent edges explicitly. Parallel independent pairs can use `with-previous`.

Ordinary property and motion tracks resolve at the requested time before the morph reads the two world-space commands. The intermediate frame interpolates their transformed pivots, dimensions, scale, directed rotation, paint, opacity and layer position. Paths offset the interpolated pivot. The final state is the original destination command with its own paragraph data, accessibility, transform and actions. Use `show_before` or `keep_after` to opt into showing both objects at the corresponding endpoint. Authored editing and static export bypass timeline visibility.

| Options on a track or linked pair | Meaning |
| --- | --- |
| `mode`, `geometry`, `text` | `auto/guided/manual`, `linear/smooth/preserve`, `whole/word/character/custom` |
| `direction`, `space`, `fidelity` | `shortest/cw/ccw/direct`, `rgb/oklab`, 24, 48 or 96 |
| `pivot`, `path` | Relative pivot [x,y]. A quadratic bend [dx,dy] or two cubic offsets [dx1,dy1,dx2,dy2] in slide units. |
| `anchors` | Up to 64 rows [source contour, destination contour, source arc, destination arc]. Zero-based contours and normalized arc positions. |
| `poses` | Up to 64 rows [source contour, source arc, local progress, dx, dy]. Offsets use the moving local frame. |
| `signature` | Two optional 128-bit hexadecimal fingerprints of glyph/style or vertex identities. Incompatible edits trigger a labelled fallback until re-anchored. |

A shape can have a validated main `payload.geometry` and 1–32 extra `payload.contours` in the same outline schema. The renderer uses even-odd fill. Single-object vertex keyframes retain their existing topology contract. The morph planner keeps compatible cubic and quadratic controls, flattens dissimilar curves adaptively, aligns winding and cyclic phase, and takes the union of arc breakpoints per anchor interval. Distinct unmatched contours scale around their centers. An open contour can be retraced to create two sides of a closing seam. The smooth mode uses cubic smoothstep. Preserve mode interpolates edge directions and lengths, distributes closure error and restores the moving centroid. Pose anchors use direct interpolation with local displacement.

The plan checks 23 interior times, authored pose times and evaluated contours. A bounded phase search can repair folds in automatic matches. These sampled segment tests cannot prove absence of all intersections, contacts between separate contours or microscopic curve artifacts. The evaluator reports `geometry`, `hybrid` (fading shape labels) or `crossfade` with a reason for unsupported outlines. A compatible SDRW is a single exposed line or polyline. Native asset bytes stay untouched.

### Navigation, limits and fallbacks

A destination transition uses `kind="morph"`, duration and a `morph` object. Each explicit link holds `from`, `to` and optional pair `options`. The source's owner determines the route. One destination can have different partners on different incoming slides. Set `automatic=false` for explicit links only. Excluded UUIDs in `exclude` cannot be linked. The route checks explicit links, unique lineage and unique asset/geometry identity before scoring type, name, shape, text, location and size. Similarity needs a mutual best score of at least .76 and a margin of .08 in both directions. Scores of .45 or higher that lack confirmation are suggestions only. The score is a heuristic, not a probability. Unmatched `enter` and `exit` support fade, cut, hold, slide and zoom. Zero matches use these effects with a diagnostic. Background fills interpolate separately.

Slide duplication and paste preserve an original lineage UUID and create fresh element and track IDs. Partial copies drop dangling edges. Deletion cleans links and exclusions in the same transaction. The validator rejects invalid owners, duplicate destinations on one route, cycles and non-finite controls. Reuse normal history, revision checks, snapshots and recovery for agent edits.

Limits include 64 edges per timeline, 64 active pairs per route, 256 stored links per destination, 16,384 candidate comparisons for similarity, 96 contours per object, 512 points per contour, 4,096 normalized points per object and 8,192 after alignment. Glyph extraction caps paragraph and run work and only reads locally discovered font files. See the [editor README](../../../applications/spt/README.md) for font dependencies and playback limitations. PowerPoint export substitutes Fade for Morph, retains authored objects, reports lost effects and exports the main outline of a compound object. There is no verified native PowerPoint Morph round trip.

### Design references

- [Sederberg and Greenwood, 1992](https://isgwww.cs.uni-magdeburg.de/~stefans/npr/entry-Sederberg-1992-PBA.html) motivate choosing correspondence separately from the paths taken by features. [Alexa, Cohen-Or and Levin, 2000](https://cris.tau.ac.il/en/publications/as-rigid-as-possible-shape-interpolation/) describe a triangulation-based alternative. The current bounded boundary method makes no claim of as-rigid-as-possible interpolation.
- [SVG paths](https://www.w3.org/TR/SVG2/paths.html), [fill rules](https://www.w3.org/TR/SVG11/painting.html) and [CSS Color 4](https://www.w3.org/TR/css-color-4/) inform path construction, nested contours and premultiplied color interpolation.
- [OpenType glyphs](https://learn.microsoft.com/en-us/typography/opentype/spec/glyf), [OS/2 embedding flags](https://learn.microsoft.com/en-us/typography/opentype/spec/os2), [fontTools pens](https://fonttools.readthedocs.io/en/latest/pens/basePen.html) and [HarfBuzz clusters](https://harfbuzz.github.io/working-with-harfbuzz-clusters.html) inform glyph decomposition, permission checks and shaping.
- [PowerPoint Morph](https://support.microsoft.com/en-us/powerpoint/morph-transition-tips-and-tricks) and the [MS-PPTX Morph extension](https://learn.microsoft.com/en-us/openspecs/office_standards/ms-pptx/68d26d78-f7f5-47ab-835d-4e6c82ff39f0) describe transition options. The exporter cannot map arbitrary SPT links, poses and click chains to those options.


### Declarative visit-history return

An object's existing fixed link record `{"slide_id":"<uuid>"}` remains unchanged. The additional record `{"kind":"return"}` requests navigation to the preceding actual slide visit, restoring that visit's cue history and elapsed time. It does not undo current-slide cues. Use the native `set_object_action` operation with an action record or null to remove it. Unknown or mixed action records are invalid, and normal transaction, reference, and locking checks still apply.

Documents containing return records declare the required feature `history-return-v1`; readers lacking it must reject the document explicitly. History is session state, bounded by the existing playback history limit, and never written back into the authored document. Return records have no fixed slide reference to remap when copied. Activating one with no previous visit raises a validation error. SVG and PPTX exports report the dynamic action as omitted. There is no expression evaluator, agent dependency, network access or executable payload associated with this action.

Regression coverage is defined in `tests/presentation_formats/test_spt_history_return.py`. Run with the paired SPT branch before release; full qualification is outstanding.


## Declarative session interactions

The optional required feature `declarative-interactions-v1` adds typed show-local variables under `extensions.session_variables`, ordered object activation sequences, and reactive text/visibility bindings. The existing document transaction, validator, history, scene compiler and playback session own these operations. No agent or external execution is involved.

Variables have stable UUIDs and boolean, number or string types; values are mutable defaults, read-only expressions referencing earlier variables, or read-only snapshots of an existing shared dataset cell. The latter uses `source: {dataset, column, row}` (zero-based row). A sequence has `kind: sequence`, `trigger: activate`, ordered `steps`, and optional `condition` / `else_steps`. Expressions are structured literal/var/op records, not executable scripts. Assignment, feedback, dismissal, navigation, visit return and cue advancement are supported. Navigation/return/cue must terminate a branch. All assignments and bindings are checked before committing the session action. The deck is unchanged by playback; session values reset for each new show.

Limits: 64 variables; 16 steps per branch; 64 expression nodes, depth 12; finite numbers within ±1e9, strings up to 1024 Unicode code points. Text binding supports a single paragraph/run; visibility only gates already-visible authored/animated objects. Bound objects cannot use typing/morph tracks or participate in slide morphs. Cross-document transfer of declarative actions/bindings is explicitly rejected; copy the whole deck or recreate references. Older readers must reject the required feature. Static exports report authored fallback/loss, not session snapshots. Automatic event chains, slide-local scope, arbitrary live chart layout and remote authorization are not part of this contract.

Conformance fixture: `tests/presentation_formats/fixtures/spt_session_vectors.json`. Native suite: `python -m pytest -q tests/presentation_formats/test_spt_declarative.py`. The paired SPT offline client reads the same fixture in its runtime test. Full paired qualification remains outstanding.
