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
- Slide content is inert data. SPT never executes scripts/macros, follows links,
  fetches remote resources or grants access based on a file path.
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

## Current capability boundary

Implemented: deterministic native package I/O, slide/element CRUD, text/shapes,
assets, theme/master/layout cascade, declarative animation, basic transitions,
pure timeline evaluation, logical display lists, SVG static export, validation,
atomic saves, optimistic concurrency, undo/redo, authorized service operations,
agent summaries and communication artifact references.

Not yet implemented: full GUI/editor/player, font shaping backend, PPTX/ODP
adapters, PDF/video export, media decoding, advanced morph, collaboration
transport, encryption/signing directly in SPT, and application-specific SLAI
Writer/SPADRA UI wiring. `capabilities()` reports these honestly.
