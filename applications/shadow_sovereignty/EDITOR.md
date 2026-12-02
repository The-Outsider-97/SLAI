# Editing the world

Press **Edit** in the top bar. The map gets an accent-coloured frame, a banner appears, and the panel on the right becomes the Edit panel.

## Leaving Edit

There are four ways out and they always work, even in the middle of a drawing, with a preview waiting, or while the server is busy:

* **Done** — in the top bar (the Edit button turns into Done), in the banner and at the top of the panel.
* **Edit** toggle — the same button again.
* **Esc** — steps back one level at a time: the outline being dragged, then the preview and the drawing, then the tool, then the selection, and finally Edit.

If an unfinished drawing, chosen pieces or a reviewed change would be lost, Done asks first. Everything already applied is saved and can be undone.

## The steps of every change

1. Choose **what to edit**: Countries, Oceans, Islands, Rivers, Lakes, Cities, Towns or Tribal territories.
2. **Select**: click (click again to deselect), **Lasso** or **Box**. Lasso and Box take what is *mostly inside* the outline, or *anything the outline touches*.
   Selected items are listed as chips you can click to drop. The list on the left also selects.
3. Use an **action** card below the selection. Each action *previews* its result: what changes, how many cells, and any warnings.
4. **Apply** (or **Enter**) to save it, or **Cancel**.

Nothing changes until Apply. A change that the server cannot make is refused with the reason, and nothing is half-done.

## Actions

| Layer | Action | What it does |
| --- | --- | --- |
| Countries, Oceans | **Unite** | Makes the selected territories one. **They do not have to touch**: islands and distant lands can share a country; a warning says they are not adjacent. Give a name, or *Absorb into* one of them to keep its name and colour. |
| Islands | **Assign islands** | Gives the selected islands and continents to a country, whoever owns them now: choose an existing country or name a new one. Nothing has to be adjacent. |
| Countries | **Detach pieces** | Choose the islands or exclaves of one country on the map and give them to a new country or to another one. |
| Countries | **Split a country** | Draw a cut through one country; the part on the new side becomes a country of its own. |
| Countries | **Move a border** | Select two neighbours and draw the area that passes from the first to the second. |
| Oceans | **New ocean region** | Draw the part of an ocean that becomes a region of its own (clipped to water). |
| Rivers, Lakes, Cities, Towns, Tribal | **Draw**, **Edit points** | Place points on the map. The SLAI Spatial Agent checks every outline (no repeated points, no zero area, no crossing itself); a lake may not cross the coast unless you allow it. Edit points: drag to move, Shift-click an edge to add, Alt-click a point to remove, Backspace removes the last point you drew. |
| All | **Properties** | Name, notes, own colour, visible, show name, for the one selected feature. |
| All | **Restore original**, **Delete** | Restore a territory's or feature's original form (everything it was made from comes back). Drawn features can be deleted; territory ownership is never deleted into a gap — unite or restore it. |
| Countries | **Restore the original world** | Replaces every territorial change with the extracted map (previewed, undoable). |

Drawing: *Snap to borders* pulls points to a nearby ownership border; *Freehand* adds points as you drag; **Move view** (or hold **Space**) lets you turn
the globe while a drawing tool is active. Names of islands and continents belong to the atlas and cannot be changed; which country owns them can.

## Undo, Redo and History

Ctrl+Z, Ctrl+Y (or Ctrl+Shift+Z) and the top-bar buttons undo and redo whole changes. They work in and out of Edit mode and survive restarting the
atlas (the history is saved up to the configured depth). **History** lists every change and shows which ones are undone.

## How political ownership is shown

*Settings → The map → Political display*: **original picture only**, **atlas borders** on the picture, or **every territory in colour**. *Automatic* keeps
the original picture until your first territorial change, then colours. The display does not depend on Edit mode: what you changed stays visible after
you press Done.

## Representation

One 2028×1014 equirectangular grid holds the owner of every cell. Disconnected pieces, holes and islands need no special handling, which is why islands
can be united under one country. Rivers, lakes, cities, towns and tribal territories are `LineString` or single-ring `Polygon` records in longitude/latitude
(a documented custom format, not GeoJSON). Project JSON (Settings → Export project) holds the owners run-length encoded, the feature records, their
lineage and the history, and can be imported back as one undoable change.

## Source-data limitations

* The baseline contains **931 unverified candidate regions**, from the source interiors plus land components with no seed. The four continents and the
  land/ocean mask are intact; Abiarra, Astaria and Nurqan keep their names as candidates.
* Hydrology extraction produced **207 river and 47 lake candidates**. They are not certified counts; branches may be separate features and some coastal
  artefacts can be candidates. Elevation warnings (a plausibility hint from the 8-bit height preview) are not a drainage simulation.
* Cell-sized features cannot resolve sub-cell topology. Near-pole rows and outlines crossing the date line are tested; outlines enclosing a pole and
  geodesic editing are not certified.
* Borders change by transferring area. Dragging the vertices of an existing political border is not implemented; drawn features have full vertex editing.
* The Spatial Agent compares *boxes* around territories on the unit sphere. Every answer says so, and shared borders are read from the map cells instead.
