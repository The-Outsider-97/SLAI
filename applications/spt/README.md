# SLAI Presentation

Open, edit and present native `.spt` decks in a local browser. Run the editable three-slide courtyard review from the SLAI v2.5 repository root.

```powershell
python -m applications.spt --demo
```

Use `python -m applications.spt` for a blank deck, or `python -m applications.spt "C:\Projects\review.spt"` to open a file. The editor uses the Python standard library, SLAI’s shared local server and the existing `jsonschema` dependency. The browser assets ship with the checkout.

## Try a branching review

1. Open the example and choose **Present**. The first slide introduces two courtyard routes.
2. Press **Right** once to reveal **Explore the entrance**. Click the text or use **Tab**, then **Enter**, to visit the hidden entrance detail.
3. Press **Left** to return to the overview with its link already revealed. Press **Right** to reach the decision slide. Linear playback skips the hidden detail.
4. Choose **Open audience window** and move that window to the audience display. The presenter sees notes and cue counts. The audience sees the current slide. Use **B** for a black screen and **Esc** to end the show.

The same native file can be opened through the editor’s **Open** button. [Download the courtyard review](examples/courtyard-review.spt)

## Authoring controls

| Task | In the editor |
|---|---|
| Structure a deck | Use the slide thumbnails to select, insert, duplicate, delete or move a slide. **Skip in linear show** keeps a detail slide available through a link or the presenter’s slide picker. |
| Set the canvas | Open **Presentation settings** to rename the deck and set width and height in points. Resizing keeps object coordinates and sizes. |
| Compose a slide | Insert text, a rectangle, ellipse, triangle, or a PNG, JPEG or GIF image. Add a description when inserting an image. Set text size, object color, slide background, names and alt text in the inspector. |
| Position objects | Drag on the canvas or edit X, Y, width and height. The grid starts at 8 points. Adjust its spacing, visibility and snapping independently. On the focused canvas, arrow keys move the selection by 1 point, or 10 with Shift. Bring a selection to the front or send it to the back while preserving its reading order. |
| Arrange a selection | Shift-click objects, or use the keyboard-accessible multiple-selection list. Align a single object to the slide, align several to their combined bounds, or distribute three or more with equal gaps. Alignment works on unlocked, axis-aligned, unscaled top-level objects. Grouped children remain editable through their local coordinate fields. |
| Build a sequence | Select an object and open **Animation sequence**. Add a fade in or fade out with a trigger, delay and duration. Use the arrows to reorder effects, **Timing** to change an existing cue, or **Remove**. A later click or an after-previous cue can replace an earlier effect on the same property. |
| Add a branch | Select an object, set **Link to slide** and apply. Links use slide IDs and survive reordering. To delete a linked destination, clear or retarget incoming links first. |
| Show and revise | Set cut, fade, wipe, push, cover or reveal and choose a direction for directional transitions. Use **Present** or **F5** for the first visible slide, and **Present from this slide** or **Shift+F5** for the current slide. **Reduce motion** preserves the order of reveals. |
| Save and recover an edit | Apply an inspector form, use Undo/Redo, or save with Ctrl/Cmd+S. Saving also applies pending inspector edits. **Save .spt** downloads the current native deck. Edits live in the running process until downloaded. |

Speaker notes are part of the saved file. The audience window omits them from its frame response and screen. Both windows run under the same local user session. Rich runs and paragraphs remain native data. The plain-text editor preserves formatting on unchanged text around an edit. Tables have a basic display view. Unsupported visual objects, including charts and native model embeds, receive a labeled placeholder in the browser.

## Comparison with Microsoft PowerPoint

The comparison uses this editor and player on SLAI v2.5 and Microsoft’s documentation for PowerPoint for Microsoft 365 on Windows. The rows describe individual tasks. They make no claim about completion time, user preference, or visual equivalence between applications.

| Workflow | SPT on SLAI v2.5 | PowerPoint for Microsoft 365 |
|---|---|---|
| Arrange a design review | Thumbnails, object list, numerical coordinates, an adjustable grid, multi-select, stacking order, alignment and equal gaps. | Supports multi-object alignment and distribution, visible gridlines, fixed guides and smart guides while dragging. [Microsoft guide](https://support.microsoft.com/en-us/powerpoint/training/guides-for-arranging-things-on-a-slide) |
| Reveal content in stages | The editor creates fades and edits trigger, delay, duration and order. The native timeline also evaluates position, scale, rotation, visibility and color. | Supports click, with-previous and after-previous starts, timing and order, with a broader library of entrance, exit, motion and emphasis effects. [Microsoft guide](https://support.microsoft.com/en-us/powerpoint/training/animate-text-or-objects) |
| Take a question or detour | Text or shapes can link to a specific slide, including a hidden detail. Back restores the actual branch point and previous cue state. Actions are declarative internal destinations. | Action buttons can target specific slides, other presentations or web pages, among other actions. [Microsoft guide](https://support.microsoft.com/en-us/powerpoint/add-commands-to-your-presentation-with-action-buttons) |
| Deliver on two displays | Synchronized local presenter and audience windows, private on-screen notes, slide and cue count, pause, blank, slide picker and keyboard-accessible links. | Presenter View provides private notes, current and next-slide previews, and a slide navigator. Windows slideshow shortcuts include next, previous, black screen and End Show. [Presenter View](https://support.microsoft.com/en-gb/powerpoint/training/use-presenter-view-in-powerpoint) · [Keyboard controls](https://support.microsoft.com/en-us/accessibility/powerpoint/use-keyboard-shortcuts-to-deliver-powerpoint-presentations) |
| Exchange or jointly edit a file | Editable native `.spt`, native SLAI asset references and static SVG output via Python. PPTX import/export, PDF export and live co-authoring are open gaps. | Uses `.pptx`, supports PDF and other export formats, and supports concurrent editing of files stored on OneDrive or SharePoint. [Supported formats](https://support.microsoft.com/en-us/powerpoint/file-formats-that-are-supported-in-powerpoint) · [Co-authoring](https://support.microsoft.com/en-us/powerpoint/work-together-on-powerpoint-presentations) |

Use SPT when the deliverable is an editable SLAI presentation with native objects, ordered interactions and agent-readable structure. A recipient who needs an editable PowerPoint file still needs a PPTX workflow.

## Format and tests

The presentation facade exposes the same edit operations and a clock-injectable `start_show()` session to Python callers. Playback and navigation leave the saved document revision untouched. [Native SPT API and package contract](../../src/utils/presentation_formats/README.md)

Run `python -m pytest -q tests/presentation_formats applications/tools/tests/test_server.py`. The two-screen and editor workflow tests use Playwright and Chromium when available. They exercise the HTTP launch surface, downloadable native bytes, cue navigation and audience rendering. The fixed legacy fixture was written by the original SPT implementation on release commit `03b54343b802b33407d0a7a2e67e34c3881fb4eb`.

### Verification on 11 December 2026

The implementation was integrated on release head `0a109c7d5f0532d4e47d510174452104c5f3a929`. Local checks used Linux, Python 3.12, pytest 8.4.2 and headless Chromium 158. The PowerPoint column above uses Microsoft’s published product documentation.

| Command | Result |
|---|---|
| `python -m pytest -q tests/presentation_formats applications/tools/tests/test_server.py --tb=short` | 55 passed, including three real-browser workflows. The duplicate-ZIP-member rejection fixture emits one expected warning. |
| `python -m pytest -q tests/test_communication_native.py tests/test_communication_integration.py tests/test_communication_unit.py tests/test_sldc.py tests/spatial_formats/test_document_facades.py --tb=line -rs` | 221 passed, 3 skipped. The skips require a second POSIX identity, an installed LSTP package and Windows file-sharing behavior. |
| `python -m pytest -q --tb=line` | Both the release baseline and updated checkout stopped with 8 collection errors and 2 skips. Six collection errors require Torch. The other two refer to `applications.splanner.app` and `train_vqc`. |
