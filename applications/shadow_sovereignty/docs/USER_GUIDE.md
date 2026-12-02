# Shadow Sovereignty: user guide

## Open it

Start the installed **SLAI Shadow Sovereignty** program, or from the SLAI folder run `python -m applications.shadow_sovereignty` (see the README). If it
does not start it says why on the start-up page (or in the terminal): it needs SLAI's environment and the real Spatial Agent.

## Look around

* **Globe / Atlas** (top bar): the same world as a sphere or a flat map. Drag to turn or pan, wheel or pinch to zoom, double-click a country to fly to it.
* **Click** a country, ocean region, island or drawn feature to see it in the panel on the right: size, place, pieces, bordering and nearby territories.
* The list on the left has tabs for **Countries, Oceans, Islands and Drawn features**, with search.
* **Settings** (gear): theme, text size, how ownership is shown, picture quality, names, backups, project export/import.

## Change the world

1. Press **Edit** (top bar). A banner shows you are editing; the panel on the right lists the tools.
2. Pick what you are working on (countries, islands, ocean regions or drawn features), select with a click, **Shift/Ctrl+click**, a **box** or a **lasso**.
3. Use a tool: **Unite** (several countries or islands become one country, they need not touch), **Assign islands**, **Detach**, **Split**, **Move border**, **Ocean region**,
   **Draw / Edit points**, **Properties**, **Restore / Delete**.
4. Every tool first shows a **preview** with warnings; **Apply** makes it real, **Cancel** drops it. Applied changes are saved immediately.
5. Leave with **Done**, **Esc** or the **Edit** button. This always works. Only *unfinished* work asks you to confirm.

**Undo / Redo** are Ctrl+Z / Ctrl+Y and survive closing the program. All tools are described in [../EDITOR.md](../EDITOR.md).

## Your data

Kept in `%LOCALAPPDATA%\SLAI\Shadow Sovereignty`: the world, the history, backups and preferences. **Settings → Export project** makes a file you can keep or move.
