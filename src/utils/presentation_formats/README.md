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

Native package I/O, revisioned edits, undo/redo, logical display lists, static SVG
export, artifact references and service authorization remain available through
the Python facade. PPTX/ODP adapters, PDF/video export, advanced morph, cloud
co-authoring and integration into the separate Writer/SPADRA interfaces remain
open. `capabilities()` exposes machine-readable editor, playback and interchange support.
