# Native spatial infrastructure

This package implements the versioned SDRW drawing and SGEO scene models used
by SLAI v2.4. The native **file format is 0.3.0** (files written by 0.1.0 and
0.2.0 are read and upgraded in memory, see [Format 0.3.0](#format-030)); it is separate
from the application version. Application facades in `src/utils/sdrw.py` and
`src/utils/sgeo.py` are not imported here (they import this package, never the
reverse; a test enforces it).

**Most callers want the facades**, not the modules below:

```python
from src.utils.sdrw import SDRWDocument
from src.utils.sgeo import SGEODocument

plan = SDRWDocument.new("Plan A", unit="mm")
wall = plan.add_line((0, 0), (1500, 0), layer="walls", create_layer=True)
plan.attach_semantics(wall, {"category": "wall"}, namespace="aec")   # stored as "aec:category"
plan.validate().raise_for_errors()          # structured ValidationReport (strict by default)
plan.save("plan.sdrw")                      # atomic; refuses to overwrite unless overwrite=True

room = SGEODocument.new("Room", unit="m")
wall = room.add_box(width=3.0, depth=0.2, height=2.7, position=(0, 0, 1.35))
with SGEODocument.open("room.sgeo") as scene:        # read-only by default; mode="write" to edit
    ids = scene.query_ids(type_name="box", limit=100)
    info = scene.inspect()
```

`SDRWDocument`/`SGEODocument` wrap one validated model with a lifecycle:
`new`/`open`/`from_bytes` → edit → `validate` → `save`. Every edit is atomic and
bumps the revision once; `apply([...ops], expected_revision=n)` runs a batch as
**one** revision (all-or-nothing, at most 1000 operations) and raises
`ConflictError` if someone else changed the document first.

### Safety model

* **Read-only by default.** `open()` returns a read-only document; edits raise
  `ReadOnlyDocumentError` (`spatial.read_only`). `close()` (or leaving a `with`
  block) forbids further edits and saves; in-memory reads stay available.
* **No lost updates.** `save()` to a path never replaces an existing file unless
  `overwrite=True`. Saving back to the file a document was opened from also
  checks that the file still has the digest it was loaded with
  (`expected_sha256` / `expected_revision` pin it explicitly) and refuses to
  replace an unrelated, corrupt or different-document file without `force=True`.
* **Atomic, verified publication.** The package is built in memory, re-read
  through the full validator, fsynced, then published with a no-clobber
  hardlink (or `os.replace` for overwrite; a rename fallback on Windows).
  A failed save leaves the previous file untouched and no temporaries.
* **Structured reports.** `validate()` returns a `ValidationReport` with every
  issue (`error`/`warning`/`info`, stable `code`, JSON pointer `path`);
  `ValidationReport.raise_for_errors()` raises the typed exception. Every
  import/export returns a `ConversionReport` (accuracy class, dropped,
  approximated, assumed). `policy=` (`strict`, `lossless_where_supported`,
  `allow_approximation`, `best_effort`) decides what a lossy conversion may do.
* **Typed errors** with stable `.code` values (`spatial.validation`,
  `spatial.schema`, `spatial.integrity`, `spatial.conflict`, `spatial.read_only`,
  `spatial.unsupported`, `spatial.limit`, `spatial.security`, `spatial.dependency`, `spatial.loss`, …);
  `error_for_code(code)` maps a code back to its class.

### Metadata, units and limits

* Metadata keys are `namespace:name` or `slai.*`. `attach_semantics(id, values,
  namespace="aec")` prefixes bare keys; a dotted key such as `aec.category`
  is rejected with a hint to use `aec:category`.
* Lengths are in the document unit. `convert_unit()` rescales geometry and
  refuses scenes that contain parametric families (their parameters carry
  units of their own). Agent records default to metres.
* Budgets: 300k structural JSON nodes per member; 1.5M for a whole document;
  16 MiB per JSON member; at most 1536 ZIP members per package; 100k entities /
  10k layers / 10k blocks / 1000 linetypes per drawing; 100k objects /
  10k families / 10k materials / 1000 images per scene; 1000 operations per batch. In practice about 75–80k
  simple entities fit under the node budget. Saving costs roughly 2.5 s per 10k
  entities because the writer validates, serialises and re-reads the package.
* SVG import allocates fresh entity ids unless `preserve_ids=True`. DXF and SVG
  export a full-sweep arc as a circle; arcs with an equal start and end angle do
  not exist.
* SGEO exports to GLB (metres, +Y up), STL (merged mesh, no units) and OBJ (one `o` block per object, no units) tessellate
  analytic primitives, NURBS and B-reps; each report lists exactly what that cost.

### Command line

```sh
python -m src.utils.spatial_formats inspect  plan.sdrw [--verify digests]
python -m src.utils.spatial_formats validate room.sgeo [--mode strict|basic]
python -m src.utils.spatial_formats convert  plan.sdrw plan.svg [--policy strict] [--overwrite]
python -m src.utils.spatial_formats convert  drawing.dxf plan.sdrw
python -m src.utils.spatial_formats convert  room.sgeo room.obj [--unit mm]
python -m src.utils.spatial_formats capabilities
```

One JSON document on stdout; exit code 0 ok, 1 failed/invalid (`code` field),
2 usage error. GLB, STL and OBJ need no backend (native codecs). DXF needs
`ezdxf`; install it with `pip install ".[spatial]"` (the extra also lists
`trimesh`, which is only used by tests as an independent GLB reader).

## Format 0.3.0 — non-destructive modifier foundation

The current format writes a bounded, explicit `modifiers` list in every SGEO or
SDRW document. Existing 0.1.0 and 0.2.0 files load only after validation against
their frozen schemas and upgrade to 0.3.0 **in memory**. Loading never rewrites
the source file. The `requires` list includes `modifier-graph-v1` only when the
list is nonempty; older readers must reject unknown mandatory features.

`SceneDocument` and `DrawingDocument` share these application-neutral APIs:

```python
modifier_id = room.add_modifier(wall)          # SGEO identity: Phase 0 executable fixture
records = room.modifiers()                     # detached serialized definitions
dag = room.modifier_graph()                    # validated dependency order
results = room.evaluate_modifiers()            # read-only, fingerprint-cached evaluation
room.update_modifier(modifier_id, enabled=False)
room.remove_modifier(modifier_id)
```

For both formats `add_modifier`, `update_modifier`, `remove_modifier` and
`reorder_modifiers` are ordinary atomic revisioned document operations. A
modifier record has strict `id`, `kind`, `version`, `target`, `operands`,
`parameters`, `enabled`, `depends_on`, and `evaluation_policy` fields. References
identify a `document_id` and `item_id`, optionally a pinned `revision` or an
opaque `subelement` identity. External references are never fetched implicitly.

Phase 0 introduced `sgeo.identity` and `sdrw.identity`. Executable Phase 1
operations are documented below; unsupported input geometry and unknown
required modifier kinds are rejected rather than silently approximated.
Subelement references have a validated contract but are reported `unsupported`
until a future evaluator provides explicit topology lineage. Do not interpret
edge indices as stable identifiers after topology-changing operations.

The evaluator preserves source objects/entities and caches detached results by
content/dependency fingerprint, not just global document revision. An unrelated
edit can reuse a cached result; a changed source or dependency cannot. Full
validation and detached atomic transactions remain authoritative. No new
general-purpose geometry kernel or numeric constraint solver is claimed.

Reproducible performance evidence can be generated with
`python -m tests.spatial_formats.benchmark_modifier_phase0 100 500 1000`
from the repository root. Output is JSON (environment, timings, and peak traced
allocations); no absolute performance promise is inferred from a single host.

## Ellipses and splines — feature `sdrw-curves-v1`

Two further SDRW entity kinds, added inside format 0.3.0 the way `sdrw-constraints-v1` was: a drawing that uses them lists
`sdrw-curves-v1` in `requires` (a reader that does not know the feature refuses the file), a drawing that does not use them is
written exactly as before and stays readable by older readers. Files declared 0.1.0 or 0.2.0 may not contain them, and their frozen
schemas are unchanged.

| kind | geometry | notes |
| --- | --- | --- |
| `ellipse` | `center`, `rx`, `ry`, `rotation` (radians, optional) | Full ellipse. `rx` is the semi-axis along `rotation`, `ry` the one at +90° from it; either may be the longer. Circumference by the arithmetic-geometric mean (machine precision), area `π·rx·ry`, analytic bounds. |
| `spline` | `degree` (1..9), `control_points`, `knots` | Non-rational, **clamped** B-spline: `len(knots) = points + degree + 1`, the first and last `degree + 1` knots equal, no interior knot repeated more than `degree` times, non-empty domain. Starts and ends at the first and last control point. Piecewise cubic Béziers and Hermite chains are exactly expressible (`add_bezier_spline`). |

```python
d.add_ellipse((3, 2), 20, 6, rotation=0.5)
d.add_spline([(0, 0), (10, 14), (22, -6), (35, 9), (48, 0)], degree=3)        # clamped, evenly spaced interior knots
d.add_bezier_spline([((0, 30), (5, 40), (10, 40), (15, 30)), ((15, 30), (20, 20), (25, 20), (30, 30))])
```

`measure`, `length`, `area` (ellipse, and a spline whose end points coincide), `bounds`, `move`/`rotate`/`scale`/`transform`, blocks and inserts, and `convert_unit` all work on
them. Spline length is integrated to about 1e-12 relative. Spline bounds are exact up to degree 3; above that they are the control
polygon's box (contains the curve, can be loose). Reflections remain refused, as for circles and arcs.

**Regions.** Ellipses and splines bound regions everywhere circles do:
* Hatch loops: `{"kind": "ellipse", center, rx, ry, rotation}`, and a `path` loop may contain `{"kind": "spline", degree, control_points, knots}` segments next to
  lines and arcs, in any order and direction (a reversed spline is the same curve walked the other way). A path of one spline segment is a closed loop when its end
  points coincide. `add_hatch` also takes the id of an ellipse or a closed spline. The filled area is exact (ellipse: π·rx·ry; spline segments by Green's theorem,
  integrated exactly because the integrand is a polynomial on each Bézier piece); bounds, even-odd nesting, transforms and unit conversion carry over.
* Region modifiers (`sdrw.boolean`, region `sdrw.offset`) take an ellipse, a closed spline (end points coincide) or a hatch containing those loops. They are
  flattened to a polygon whose distance from the curve is at most the evaluation policy's tolerance (guaranteed: convex-hull bound for splines of every degree);
  the result is reported `approximate`. An open spline is not a region, but `sdrw.offset` offsets it as a curve (flattened within the tolerance, reported as
  approximate, with `source_flatten_tolerance`). GEOS is the numerical backend, as for circles.
* Region operations still produce polygon loops (GEOS returns polygons), so a boolean of two ellipses is a polygon-bounded hatch, not an ellipse arc.

* **SVG**: `<ellipse>` (a rotation is written as `data-rotation` plus the matching `transform="rotate(deg cx cy)"`) and a cubic-Bézier `<path data-kind="spline">`
  (degree above 3: SVG has no primitive for it, so a polyline `L` path within `svg_spline_tolerance`, a millionth of the spline's size, is drawn and the export
  report says so) carrying the exact `data-degree`, `data-knots`, `data-points`. Coordinates are written in the same axes as every other
  entity. Import reads those back exactly and refuses a file whose display path or transform disagrees with its exact parameters; a plain `<ellipse>` without
  a transform is also read. A `transform` is accepted on `<ellipse>` only.
* **DXF**: `ELLIPSE` (the major axis follows the longer semi-axis, ratio ≤ 1) and open clamped `SPLINE`, both ways; the same two as `HATCH` boundary edges
  (a full `EllipseEdge`, a non-rational `SplineEdge`). A partial elliptical edge, or a rational or periodic spline edge, is still flattened to a polygon and reported. Import refuses, or with `skip_unsupported=True`
  skips and reports: elliptical arcs, splines given by fit points only, rational (weighted), closed or periodic splines, and elevated/3D entities.

## Phase 1 — executable modeling, scope and accuracy

Install the explicitly optional numerical geometry backends with
`pip install -e ".[spatial]"` (or install the `spatial` extra in the SLAI
environment). This uses the established spatial format engine, existing atomic
document transactions and the Phase 0 modifier DAG. **Opening a file never
executes a modifier.** Call `evaluate_modifiers()` to return detached output
records and diagnostics; the original geometry remains authoritative.

Run `python -m tests.spatial_formats.benchmark_modifier_phase0 --phase1 50 250`
for local modifier-add, cold/warm evaluation, changed-operand invalidation and
traced-allocation baselines. These are measurements, not machine-independent
performance guarantees.

| SGEO operation | Supported evaluator | Important limitation |
| --- | --- | --- |
| `sgeo.boolean` (`union`, `intersect`, `subtract`) | Exact polyhedral boundary for aligned analytic boxes; Manifold3D for general closed, positive-volume triangle surfaces; transforms accounted for | General B-rep exact Booleans are not provided; analytic inputs are tessellated by the mesh backend |
| `sgeo.split` | Select one side of a plane; exact axis-aligned box halfspace, or capped triangle mesh split | The other side is not automatically inserted as a second object; mesh split uses a numerical backend |
| `sgeo.bend` | Conforming shared-edge subdivision and mesh deformation along local X, Y or Z (X bends toward Y, Y toward Z, Z toward X) | Display-only numerical deformation; no self-intersection guarantee or persistent face naming |
| `sgeo.chamfer` | Chamfer all edges of an analytic local box with `amount`, `depth`, `segments` | Convex-box backend only; curved segmented bevels are polygonal approximations, not exact B-reps |

For SGEO box chamfers, `amount` and `depth` are the two adjacent-face
setbacks: X-face toward Y uses `amount` and toward Z uses `depth`, with the
corresponding cyclic convention for Y and Z faces. `segments=1` makes a flat
cut; higher values facet the convex rounded transition. Both setbacks must fit
inside the box. This is a documented local-frame construction, not a claim of
compatibility with another CAD application's edge-specific chamfer settings.

| SDRW operation | Supported evaluator | Important limitation |
| --- | --- | --- |
| `sdrw.boolean` | Union, intersection, difference of closed polylines, circles and solid hatch regions; outputs hatch boundaries with holes/multiple regions | GEOS numerical overlay; curved contours are discretized under an explicit sampling budget |
| `sdrw.trim`, `sdrw.extend` | Intersection of two finite straight lines; select `start` or `end` | Curves and polyline boundaries are not yet supported |
| `sdrw.offset` | Exact circle-radius change; planar GEOS offset of open lines or buffered closed regions | Multi-line offset disconnections are rejected rather than silently merged |
| `sdrw.bend` | Subdivided open line/polyline bend on local X or Y | Display-only approximation; closed regions are not supported |
| `sdrw.chamfer` | Trim polyline corners with separate incoming `amount` and outgoing `depth`; one segment makes a straight chamfer, more segments approximate a rounded quadratic corner | Does not yet support selecting specific topology-stable edges or chamfering pairs of independent lines |

Each operation has a **strict parameter contract** and one or zero operand
references. The evaluator refuses an `exact` policy where no exact geometric
algorithm is available. `tolerance_controlled` requires an explicit positive
absolute or relative tolerance, but is **not a mathematically certified global
error bound**. `display_only` explicitly permits mesh/polygonal deformation.
`bounded_approximation` is reserved for future algorithms with proven bounds;
these current backends refuse it. Empty CSG results are reported as `empty`.

Example (3D box intersection with non-destructive history):

```python
doc = SGEODocument.new("CSG")
a = doc.add_box(size=(2, 2, 2))
b = doc.add_box(size=(2, 2, 2), center=(1, 0, 0))
mid = doc.add_modifier(a, kind="sgeo.boolean", operands=[b],
                       parameters={"operation": "intersect"},
                       evaluation_policy={"mode": "exact"})
result = doc.evaluate_modifiers()[0]
assert result["diagnostics"]["backend"] == "axis-aligned-box"
```

### SDRW parametric constraints

`DrawingDocument.set_constraints([...])` stores a bounded, versioned constraint
set under the existing `slai.constraints.v1` metadata key and declares
`sdrw-constraints-v1` in the manifest's required features. The solver supports
point/line `coincident`, `distance`, `horizontal`, `vertical`, `parallel`,
`perpendicular`, `equal_length` and `angle` constraints. It returns a numerical
least-change **proposal** by default, or applies valid solutions in one
revision-checked transaction:

```python
doc.set_constraints([{"kind": "horizontal", "entities": [line_id]}])
preview = doc.solve_constraints()           # no mutation
doc.solve_constraints(commit=True)         # atomic only if all constraints pass
```

Fixed entities are selected with `fixed_ids`. Infeasible systems fail without
partial writes. Solver proposals are not a global symbolic constraint system;
general arc/circle constraints, expression trees and automatic re-solving after
every unrelated edit remain future work.

**Interchange note:** GLB/STL/OBJ and DXF/SVG currently export **source**
geometry, not evaluated modifier results. Loss reports now explicitly list
modifier history and evaluated geometry as dropped. Bake-to-geometry and native
cross-format modifier fidelity are not claimed by this release.

## Phase 2 — SLDC editable technical sheets and coordinated references

`src.utils.sldc` now recognizes the SLDC 1.1 `technical-sheets` required feature.
Its native document extension, `slai.technical_sheets`, contains versioned,
editable drawing sheets. It is not an SVG/PDF blob: each element has a stable
native ID, physical sheet coordinates (millimetres, origin at the upper-left),
geometry and appearance. Supported primitives are lines, rectangles, ellipses,
arcs, open/closed polylines, text and dimensions. The extension is read and
validated without invoking any renderer or resolving external dependencies.
All new technical sheets are explicitly 1.1; v1.0 and the frozen 0.1 legacy
container remain readable without an implicit migration.

```python
from src.utils import sldc

pkg = sldc.new_package("A101 notes")
sheet = {"id": "A101", "title": "Section", "page": {"size": "A3"},
         "elements": [{"id": "wall", "kind": "rect",
                       "geometry": {"x": 25, "y": 30, "width": 150, "height": 20},
                       "style": {"stroke": "#000000", "fill": "#eeeeee"}}]}
pkg = sldc.add_technical_sheet(pkg, sheet)
pkg = sldc.edit_sheet_element(pkg, "A101", "wall",
    geometry={"x": 25, "y": 30, "width": 160, "height": 20})
pkg = sldc.apply_sheet_operations(pkg, "A101", [
    {"op": "update_element", "id": "wall", "changes": {"visible": True}},
    {"op": "set_title", "title": "Section A-A"},
], expected_revision_id=sldc.revision_id(pkg))
pdf = sldc.render_sheets_pdf(pkg)  # Explicit, optional reportlab backend
svg = sldc.render_sheet_svg(sldc.sheets_of(pkg)[0])
pages, cache, dirty = sldc.incremental_sheet_render(pkg)
flow, cache2, dirty_pages, remeasured = sldc.plan_document_pages(pkg)
```

The native edit is a **copy-on-write revision**, uses existing SLDC revision
lineage, clears obsolete signatures and never edits the source in place.
An atomic edit batch can add, update, delete, unlock and reorder elements, or
change the sheet title and page setup; whole sheets can be added or removed.
Locked elements cannot be edited or removed before an explicit unlock.
`expected_revision_id` prevents lost updates to an outdated document.
Each sheet may hold 8192 elements, with a
50,000-element document budget. Geometry, styles, source references and page
bounds are validated before writing. The returned SVG/PDF bytes are explicitly
*derived output*: the native elements remain independently editable.

An element can optionally carry a revision-pinned, digest-checked provenance
reference to `slai.sgeo` or `slai.sdrw` (`format`, `document_id`, `item_id`,
`revision`, optional `sha256`). `resolve_sheet_references(pkg, sources)` uses
**only documents the caller explicitly supplies**: status is `resolved`,
`unavailable`, `mismatch`, `stale`, `missing` or `changed`. Neither opening a
package nor exporting a sheet runs external geometry or downloads files. The
native sheet acts as an independently editable snapshot, not a live BIM view.

`plan_document_pages` provides a bounded, deterministic **estimated** page-flow
plan for paragraphs, headings, tables, equations, figures and explicit page
breaks, accounting for sections, columns, margins and page bands. It caches
individual block measurements by content and section width, then reflows
downstream pages while reporting dirty pages. Native technical-sheet pages
carry exact physical dimensions; text-flow heights are *estimates*, not a
claim of pixel-identical pagination with SLAI Writer. Large unsplittable
objects are rejected instead of silently clipped.

For supported sheet vector primitives, the PDF and SVG backends are compared
in regression tests through **independent Poppler and Cairo rasterizers**
(at one-pixel geometric tolerance). Text and dimensions additionally undergo
PDF text-extraction checks. This does **not** establish visual parity for
arbitrary rich-text SLDC documents; complete font shaping, footnotes, complex
tables, section imposition, live SGEO/SDRW projections, editable PDF import,
and Writer desktop integration still require separate implementation and
end-to-end QA. Standard PDF fonts cannot encode arbitrary Unicode, so this
backend explicitly refuses such text until a proper font-embedding pipeline
is supplied; the SLDC native text and SVG retain Unicode.

## Format 0.2.0 (historical)

`format_version` was `0.2.0` for both formats. A 0.1.0 package still opens: it is
validated against the frozen 0.1 schema *and* a content rule (a 0.1.0 file may not
contain anything newer, even if the JSON would otherwise pass), then upgraded in
memory by adding the empty registries. `source_version` tells which version a
document was read from; saving now writes 0.3.0 and never touches the original
file. The manifest `requires` list is computed from the content, so a drawing or
scene that uses none of the new features still declares only the old ones. A reader
refuses a `requires` entry or a version it does not know instead of guessing.

### SDRW: text, dimensions, hatches, blocks, linetypes

| Feature | Model |
| --- | --- |
| `text` | `position`, `text` (up to 10,000 characters, newlines and tabs allowed), `height`, `rotation`, `halign` (`left`/`center`/`right`), `valign` (`baseline`/`bottom`/`middle`/`top`), optional `width` (wrap), `line_spacing` (0.25 to 4), `font`. `text_layout()` estimates the line breaks and extents; it does not shape real fonts. |
| `dimension` | `dim_type` is `linear`, `aligned`, `angular`, `radial` or `diameter`, defined by its points (`p1`, `p2`, `dimline_point`, `angle`; `center`, `arc_point`; `point`). Optional `text` override, `text_height`, `text_position`, `precision` (0 to 8), `suffix`, `arrow_size`. The measured value and display string are **derived** (`dimension_value`, `dimension_text`), never stored, so they cannot go stale; `dimension_primitives` gives the lines, arrowheads and text that draw it. |
| `hatch` | `boundary` is 1 to 256 loops (`polygon`, `circle` or `path` of line and arc segments; loops may not cross), `pattern` is `solid`, `lines` or `cross` (patterned hatches need `spacing`), `angle`. Area is derived from the boundary. |
| `linetype` | A named dash pattern in drawing units, DXF style: positive is a dash, negative a gap, `0` a dot. `continuous` is built in. Layers and entity styles reference one by name (`linetype`, `linetype_scale`); a linetype in use cannot be removed. |
| `block` and `insert` | A block is `{name, base_point, entities}`; an `insert` places it at `position` with `rotation` and a **uniform positive** `scale` (mirrored or non-uniform inserts would turn circles and arcs into curves the model cannot hold). Blocks may nest at most 8 deep, must be acyclic and expand to at most 2,000,000 primitives. Content on layer `0` takes the layer of the insert when exploded. `explode()` replaces inserts by their content. |

The editing API is `add_text`, `add_dimension_linear/aligned/angular/radial/diameter`,
`add_hatch`, `define_linetype`, `define_block`, `add_insert` and `explode`; each edit is
one atomic revision.

### SGEO: NURBS, B-rep, materials, textures

**NURBS.** `nurbs_curve` and `nurbs_surface` carry `control_points`, `degree` (1 to 12),
clamped `knots` and optional positive `weights`; the document helpers fill uniform clamped
knots. Rational weights represent circular arcs exactly. A surface is a rectangular grid
(at most 65,536 control points). `analyze` and `surface_area` measure a surface on a
tessellation.

**B-rep.** `brep` is a native boundary representation stored as JSON:
`{vertices, curves, surfaces, edges, faces}`.

* Edge carriers: line, circle, nurbs. Face carriers: plane, cylinder, cone, sphere, torus,
  nurbs. A face has one outer loop and any number of hole loops of oriented coedges
  (`edge`, `forward`, optional `pcurve`), so faces are *trimmed*.
* Validation checks every index, that each loop is connected and each edge meets its
  vertices, that a *closed* shell uses every non-degenerate edge exactly twice with opposite
  senses, and the Euler characteristic. An open shell is a valid sheet (it has no volume).
* Faces on periodic surfaces (cylinder, cone, sphere, torus) must be cut by seam edges that
  appear in the loop twice; degenerate pole edges need a `pcurve`. The builders below do this
  for you.
* The natural normal is dP/du x dP/dv and points outward unless `reversed` is set.
  An inward-facing closed solid is reported (`brep.inverted`, negative volume), and `volume()` refuses it.
* Builders: `brep_box`, `brep_cylinder` (also cones through `radius_top`), `brep_sphere`,
  `brep_torus`, `brep_extrusion(profile, depth, holes)` (concave profiles and holes; self-intersecting
  or overlapping loops are refused) and `brep_from_nurbs_surface` (an open sheet). The document
  methods are `add_brep`, `add_brep_box`, `add_brep_cylinder`, `add_brep_sphere`, `add_brep_torus`,
  `add_brep_extrusion` and `add_brep_sheet`.
* **There is no general B-rep modelling kernel**: no curved-solid booleans, fillets,
  chamfers or general surface offsets, and STEP geometry is not read (only the
  optional STEP backend's validation exists). Native B-rep editing remains scaling,
  rigid transforms and complete replacement. The restricted rectilinear box
  operations below are separate and do **not** alter this limitation.
* **Measures are tessellation based.** `volume`, `surface_area` and `analyze` mesh the faces
  (`resolution`, default 64 segments per circle, at most 128). They are exact for planar solids and converge
  for curved ones: about 0.5 % volume error for a sphere at 128 segments. Shared edge samples make the
  mesh watertight; the per-face budget is 60,000 triangles and the whole mesh obeys the scene mesh limits.
  `world_bounds` of a curved B-rep is a conservative box (a few percent loose), exact for flat solids.

### Rectilinear modeling and native animation extension

SGEO exposes two deliberately restricted, deterministic CAD operations:

* `boolean_boxes(first_id, second_id, operation)` accepts only **world-axis-aligned boxes with
  translation-only world transforms**. `operation` is `union`, `intersection` or `difference`.
  The result is an indexed mesh with an exact planar polyhedral boundary, not an editable B-rep or
  a kernel feature history. Empty results return `None` without a revision. Edge/corner-only
  contact that produces non-manifold geometry is explicitly rejected.
* `offset_box_faces(object_id, distance)` moves all six box planes inward/outward, preserving
  sharp, mitered corners. Object/ancestor transforms must be rigid. It creates a *new* object;
  a collapsing inward offset is rejected. This is not a round-edged Euclidean solid offset.

Neither operation provides fillets, arbitrary rotations in a Boolean operand, NURBS/B-rep
Booleans, general offset surfaces or STEP conversion. Those require a verified professional
CAD-kernel backend with explicit topological reference mapping.

Versioned, declarative animation clips can be stored at document metadata key
`slai.animation.v1` without requiring a new schema in the 0.2.0 generation. This is an **opt-in metadata
extension**: older readers can open the file but may display only the static pose. Each clip has
`duration` in seconds and bounded `tracks`, each with target `object_id`, `property`,
`interpolation`, and strictly increasing `{time, value}` keyframes. Supported properties are:

* `translation`: local translation delta `(x, y, z)`, step/linear interpolation.
* `rotation_angle`: scalar angle in radians about a fixed local `axis`, step/linear interpolation.
* `parameter.NAME`: independent numerical family parameter, step/linear interpolation;
  `integer` parameters require step interpolation.
* `visibility`: boolean, step interpolation only; visibility inherits to children.

Animation is evaluated with `document.evaluate(time_seconds)` into a **detached state**.
Static transforms remain authoritative; animation deltas compose after them. Family parameters
are regenerated only on the detached state; repeated nonsequential evaluation leaves the original
project unchanged. Time beyond the first/last keyframe is clamped. There is no looping, IK,
skin deformation, quaternion interpolation, frame-rate playback, temporal constraint solver, or
continuous collision detection yet. The extension validates target references on load/save and
rejects malformed or excessive tracks; `set_animation(None)` removes it atomically.

```python
from src.utils.sgeo import SGEODocument

doc = SGEODocument.new("Moving assembly")
moving = doc.add_box(size=[1, 1, 1])
doc.set_animation({
    "duration": 2.0,
    "tracks": [{"object_id": moving, "property": "translation", "interpolation": "linear",
                "keyframes": [{"time": 0.0, "value": [0, 0, 0]},
                              {"time": 2.0, "value": [2, 0, 0]}]}],
})
assert doc.evaluate(1.0).world_bounds(moving)[0][0] == 0.5
doc.save("moving.sgeo")
```

**Materials.** A material is a glTF-style metallic-roughness record: `base_color` (linear RGBA),
`metallic`, `roughness`, `emissive`, `alpha_mode` (`opaque`, `mask` with `alpha_cutoff`, `blend`),
`double_sided`, and up to five texture slots (`base_color`, `metallic_roughness`, `normal` with `scale`,
`occlusion` with `strength`, `emissive`), each with `image`, `wrap_u`/`wrap_v` (`repeat`, `clamp`,
`mirror`) and `filter` (`linear`, `nearest`). An object points at one material with `material`; there
is no inheritance, and only an object with geometry can have one. A material in use, or an image a material
samples, cannot be removed. The API is `add_material`, `update_material`, `set_texture`, `clear_texture`,
`set_material`, `material_of`, `remove_material`.

**Textures.** `add_image` embeds a PNG or JPEG. The bytes are checked **structurally** (signature, chunk
and marker layout, checksums, dimensions) and **never decoded**, so a hostile image cannot reach a decoder
through this package. Limits: 1000 images, 32 MiB each and 64 MiB in total, at most 16,384 pixels per side
and 8192 x 8192 pixels in all. Identical bytes are stored once. Images travel as `textures/sha256-<hex>.png|jpg`
members, byte for byte; the scene lists them in `images` with the member `path`.

**UV coordinates.** A mesh may carry `uvs`, one `[u, v]` per vertex. The origin is the **bottom-left** of the
image with `v` pointing up (glTF's top-left origin is converted on GLB export and import). Values may exceed
`[0, 1]` for tiling. `tessellate(..., uvs=True)` generates them: each box face is a unit square, a
cylinder wraps `u` once around, a sphere maps longitude/latitude, B-reps and NURBS surfaces normalise per
face. Mesh vertices, faces and UVs are stored in content-addressed `geometry/sha256-<hex>.bin` members
(f64 vertices and UVs, u32 faces); NURBS and B-reps stay inline JSON.

### Exchange of the new content

* **DXF** (`ezdxf`), SDRW to DXF and back: points, lines, polylines, circles and arcs as before;
  `text` as `TEXT`, or `MTEXT` when it has several lines or a wrap width; `dimension` as `DIMENSION` with a
  rendered block so any viewer shows it; `hatch` as `HATCH` (polyline or edge boundaries, solid or
  user-defined lines); `insert` and `block` as `INSERT` and `BLOCK`; linetypes as `LTYPE` entries; true colour,
  lineweight, linetype and linetype scale. What cannot be represented is refused, or skipped with
  `skip_unsupported=True`; either way the report lists it. Known approximations: multi-line text uses the CAD
  pitch of 5/3 x text height; dimensions are drawn by the reader's dimension style, so arrowheads can differ;
  on import `DIMLFAC`, non-decimal units and unreachable blocks (not used by model space) are ignored, and
  hatch patterns are approximated by lines.
* **SVG** is an *export* format for the new kinds. Text becomes `<text>`, hatches become paths, dimensions become
  lines and text, inserts are expanded, and linetypes become `stroke-dasharray`. Such files cannot be imported back
  (they are refused, not guessed); the original primitives, ellipses and splines still round-trip.
* **GLB**, SGEO to GLB and back, native codec (no `trimesh`): the scene graph becomes nodes, geometry is tessellated
  to triangles (analytic, NURBS and B-rep objects lose their exact definition, which the report states),
  materials, textures and UVs are written and read back, and object ids are kept in `extras.slai.id` so identity
  survives. Z-up to Y-up, metres, and float32 storage are the documented conversions. On import, extensions
  (including `KHR_*`), animations, skins, sparse accessors, external or data-URI buffers, `TEXCOORD_1`,
  non-triangle modes and sheared node matrices are refused rather than skipped; triangles collapsed by float32
  are dropped and reported.
* **STL** drops materials, textures and UVs (the report says so) and tessellates B-reps; the result is a closed
  solid after welding.
* **OBJ** (Wavefront, UTF-8 text) carries geometry and the `o`/`g` object names only. Export writes one `o` block per
  triangle-mesh object with global 1-based indices; units, materials, hierarchy, identity and semantics are dropped
  and the report says so. Import keeps `v` and `f`, splits every group into its own object with only the vertices
  its faces use, fans polygons of more than three corners into triangles (exact for convex polygons only; the count is
  reported), counts and drops normals, texture coordinates, `mtllib`/`usemtl`, smoothing groups, points and lines,
  and refuses free-form curves and surfaces. OBJ states no unit, so import requires one (default `mm`) and reports it
  as an assumption. Limits: 64 MB, 2 000 000 faces, 4 000 000 vertices, 10 000 groups.

## SDRW <-> SGEO: lifting and projecting

`adapters/slai_dimension.py` moves content between the two native formats. There is no shared schema: each direction is a declared mapping, and
the returned `ConversionReport` is computed from the actual document (`dropped`, `approximations`, `assumptions`, and `object_mapping` from each
source id to the ids built from it). `policy="strict"` or `"allow_approximation"` refuses before anything is built, as for the exchange formats.

| Call | Carried over | Approximated (reported) | Dropped (reported) |
|---|---|---|---|
| `drawing_to_scene(drawing, elevation=, extrude=, unit=)` | points, lines, polylines; convex closed polylines and circles as solids when `extrude` is given; **splines as the same NURBS curve** (control points, degree, knots); **ellipses as their exact rational quadratic NURBS**; **text and dimensions as annotation nodes** holding the whole entity in `slai.annotation` metadata | circles and arcs as chords; text and dimensions have no 3D geometry, so a 3D viewer does not draw them; dimension suffix/override text is not rescaled when `unit` changes | hatches, inserts, blocks, layer visibility, document metadata |
| `scene_to_drawing(scene, view="plan"/"front"/"side", unit=, curve_tolerance=)` | points, segments, boxes, spheres, axis-aligned cylinders, convex meshes (parent transforms applied); **non-rational NURBS curves as the exact 2D spline of the projected control points**; a lifted ellipse (or any projected 9-point rational ellipse form) as an exact ellipse; in `plan`, annotation nodes written by `drawing_to_scene` back as text and dimension entities, shifted by any translation they received | mesh, NURBS surface and B-rep outline = convex hull of the (tessellated) projected vertices; side-on cylinders as inscribed polygons; other rational curves sampled to a polyline (worst deviation measured and reported, `curve_tolerance` sets the target) | extrusions and other kinds, materials, animation, modifiers, families; depth by definition; annotation nodes outside the plan view, under a rotated/scaled parent, or with a malformed record |

A projection cannot be inverted, so its report class is `projection`. Source ids are written to the target metadata (`slai.source_*`). An orthographic
projection is affine, which is why a non-rational NURBS curve (and the ellipse form) projects exactly. A rational curve has no 2D spline form; its sampling
tolerance is checked at three points per chord, which is a test, not a proof, and the report says so.

## Responsibilities

| Module | Responsibility |
| --- | --- |
| `common` | Units, UUIDs, bounded JSON, metadata, affine transforms, modifier contracts, references and dependency graph |
| `sdrw` | Layers, 2D primitives, text, dimensions, hatches, blocks, linetypes, measurements, constraints and drawing transactions |
| `sgeo` | Hierarchy, analytic/mesh/NURBS/B-rep geometry, materials and textures, solids, tessellation, typed families and transactions |
| `container` | Deterministic ZIP transport, hashes, binary mesh and texture members, version migration and validated publication |
| `verification` | Local JSON schemas, semantic validation and conversion reports |
| `adapters` | Explicit, bounded exchange subsets: SVG, DXF (`ezdxf`), native GLB, STL and OBJ; optional DWG/STEP/IFC backends |

Coordinates use the document's declared length unit. SGEO is right-handed,
+Z up; transforms are flat row-major 4×4 matrices acting on column vectors.
Angles are radians. Area and volume measurements use squared/cubed document
units. The parameter evaluator tracks length and angle dimensions separately.

## Drawing edits and saving

```python
from src.utils.spatial_formats import Drawing, load_package, write_document
from src.utils.spatial_formats.sdrw import apply_drawing_operations

plan = Drawing("Plan", unit="mm")
wall = plan.add("line", {"start": [0, 0], "end": [4000, 0]})
apply_drawing_operations(plan, [
    {"op": "add_layer", "name": "Walls"},
    {"op": "update", "id": wall, "value": {"layer": "Walls"}},
], expected_revision=plan.revision)
sha256 = write_document("plan.sdrw", plan)
restored = Drawing.from_package(load_package("plan.sdrw"))
```

Drawing batches support `add`, `remove`, `update`, `transform`, `add_layer`,
`remove_layer`, `rename_layer` and `layer_visibility`. Entity updates preserve
IDs and primitive kinds. Transform values use the existing 3×3 planar similarity
matrix convention. Renaming a layer updates its entity references; removing a
referenced layer fails. Caller-owned geometry, style and metadata are detached.

Both drawing and scene batches commit once, under the model's mutation lock.
Every operation validates the candidate; a failure leaves the original state
and revision unchanged. `expected_revision` provides optimistic concurrency.
Operations must be ordered so references exist when used. Public collections
remain mutable for compatibility: direct list/dictionary edits bypass these
transaction and revision guarantees. Use the mutation APIs for concurrent work.

`write_document` captures manifest and payload under one lock, then releases it
before encoding and I/O. `write_package` remains available for detached,
explicit manifest/payload callers. Saves validate a temporary archive before
publication, never overwrite without `overwrite=True`, and return the digest of
the exact published bytes. Atomic no-clobber saves require hardlink support on
the destination filesystem; unsupported filesystems raise `ConflictError`
without exposing a partial destination. Overwrites use atomic replacement.
This is an atomic visibility guarantee, not a cross-process edit lease or a
power-loss durability guarantee for the directory entry.

## Parametric family lifecycle

```python
from src.utils.spatial_formats import Scene
from src.utils.spatial_formats.common import new_id
from src.utils.spatial_formats.sgeo import apply_scene_operations

scene = Scene("Components", unit="m")
family = {
    "id": new_id(), "name": "Block",
    "generator": {"kind": "builtin.box_v1"},
    "parameters": {
        "width": {"type": "length", "default": 2, "min": 0.1},
        "depth": {"type": "length", "default": 1, "min": 0.1},
        "height": {"type": "length", "expression": "width * 2"},
    },
}
_, instance = apply_scene_operations(scene, [
    {"op": "add_family", "value": family},
    {"op": "instantiate", "family_id": family["id"], "parameters": {"width": 3}},
])
apply_scene_operations(scene, [
    {"op": "parameters", "id": instance, "value": {"width": 4}},
])
```

`parameters` replaces the instance override map; omitted parameters use family
defaults. `update_family` takes `id` and a complete replacement `value` with the
same ID, regenerating every dependent instance atomically. Invalid overrides or
geometry roll back the entire update. `remove_family` refuses definitions still
in use. Stored instance geometry must match the allowlisted generator and
resolved overrides, including when loading a file.

Parameter declarations are validated in one evaluator, shared by families and
standalone parameter evaluation. Derived parameters cannot also define defaults
or be overridden. Bounds and read-only flags are typed, dimensions are checked,
and generators require positive **length** parameters. Arbitrary executable
code is never used. The built-in generators remain box, sphere and cylinder.

`Scene.world_transforms()` resolves each parent chain once;
`Scene.bounds_by_object()` returns a consistent snapshot of geometric-object
AABBs. `objects_within_bounds` reuses that batch calculation. These bounds are
conservative broad-phase bounds, not exact intersection tests.

## Exchange scope and validation

- DXF (`ezdxf`): planar primitives, text, dimensions, hatches, blocks and linetypes (see
  [Exchange of the new content](#exchange-of-the-new-content)), declared units, layer names and
  visibility. Unspecified/unsupported source units require an explicit `unit` override.
  An override interprets numeric coordinates in that unit; it does not rescale.
  Paper-space content, unsupported entities, bulges, elevations and non-default
  OCS extrusion are refused.
- GLB (native, no third-party backend): triangle meshes, hierarchy, PBR materials, PNG/JPEG textures and
  UVs, converted between SGEO +Z and glTF +Y. Scene export converts positions and local translations
  to metres; the standalone mesh export assumes metre-valued coordinates.
  Float32 conversion that collapses triangles is rejected on export. Preflight checks
  embedded buffer ranges, accessor sizes, references, graph cycles and expanded
  instance budgets before any array is decoded. Animations, skins, sparse accessors, morph targets,
  extensions and external resources are refused.
- SVG: a deliberately narrow UTF-8 primitive subset on import. Native `data-unit` survives
  round-trips. Viewport transforms, root styling, foreign namespaces, nested
  content and document declarations are refused. General path import and rich
  styling remain unsupported. Arcs are written as `path` elements carrying exact
  `data-cx/cy/r/start/end` attributes and are re-imported only when the path
  data agree with those parameters; any other path is refused. Text, hatches, dimensions and
  inserts are written for viewing only.
- STL and OBJ remain triangle-only presentation formats (OBJ also keeps object names). DWG, STEP and IFC retain
  their explicit optional-backend contracts; this package provides no B-rep
  modelling kernel and does not promise lossless industrial CAD/BIM round-trips.

Native files validate against the bundled schemas using a local reference
registry, then against model invariants. ZIP sizes, compression ratios, hashes,
JSON structures and hydrated mesh expansion are bounded. Highly compressible
writer output uses stored ZIP members when needed to satisfy the same limits
as the reader. The schemas reject unknown/missing document fields rather than
allowing constructor defaults to repair malformed persisted documents.

## Regression checks

```sh
python -m pip install pytest pytest-cov jsonschema
python -m pytest tests/spatial_formats -W error
# Exercise the optional exchange backends as well (ezdxf for DXF, trimesh as an independent GLB reader):
python -m pip install numpy ezdxf trimesh
python -m pytest tests/spatial_formats -W error --cov=src.utils.spatial_formats
```

CI covers Python 3.12/3.13 on Linux and Windows with core-only and exchange-enabled
installations. The duplicate-ZIP-member test explicitly expects its construction
warning and still verifies reader rejection; warnings are not globally hidden.
