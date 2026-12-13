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

Launch the local editor and three-slide example with `python -m applications.spt --demo`.
The guide covers visual editing, speaker notes, branching and the feature comparison with Microsoft PowerPoint. [Editor guide](../../../applications/spt/README.md)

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
editor runs from the [SPT repository](https://github.com/The-Outsider-97/SPT/tree/codex/spt-authoring-motion)
in `applications/spt`. Shared format readers, validation, history and the
animation compiler live here. Install Pillow for raster import and conversion.

### Package negotiation

Version 1.0.0 keeps the original part layout. The writer derives required
features from the document. The reader checks them against both the supported
set and actual content before exposing a document. Older decks need no migration.
Only using a new feature changes these declarations. Keep the original file
when opening a new deck with a reader that reports an unknown requirement.

| Requirement | Added semantics |
| --- | --- |
| `shape-text` | A shape can own the same paragraph and run structures as a text object. |
| `vector-media` | Visual payloads refer to verified media by SHA-256. The package embeds original bytes, including native drawings. |
| `vertex-geometry` | An optional base outline uses normalized coordinates, stable IDs and an explicit open or closed flag. |
| `keyframe-styles` | Property keys, segment easing, relative motion, pivots, colors, typography and compatible geometry. |
| `advanced-path` | Extended path recipes with smoothing, handles, arc-length lookup or reverse travel. |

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
  plus `dx,dy` for a cubic. Morphing requires identical component, closed flag,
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
