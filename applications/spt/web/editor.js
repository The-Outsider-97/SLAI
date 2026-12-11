import { createClient, queryString } from "/api/client.js";
import { byId as $, display, notesOf, svg, textOf } from "./scene.js";

const api = createClient({ slug: "spt" });
const surface = $("canvas");
const selection = new Set();
const drafts = new Set();
let model,
    drag,
    editingTrack,
    busy = false,
    navigating = false;
let saved = sessionStorage.getItem("spt-saved") || "";
const previews = new Map();
let previewRevision,
    previewObserver,
    previewQueue = [],
    previewsLoading = 0;
const version = () => ({ generation: model.generation, revision: model.revision });
const signature = () => model.generation + "/" + model.revision;
const dirty = () => model && (drafts.size || saved !== signature());
const chosen = () => model.slide.elements.filter((o) => selection.has(o.id));
const numeric = (id) => Number($(id).value);
const coord = (value, digits = 3) => Number(value.toFixed(digits));
const tracks = () => model.slide.timeline.tracks.slice().sort((a, b) => (a.order || 0) - (b.order || 0));
function message(value, error = false) {
    $("status").textContent = value;
    $("status").classList.toggle("error", error);
}
async function run(fn) {
    if (busy) return;
    busy = true;
    try {
        await fn();
    } catch (e) {
        message(e.friendly || e.message, true);
    } finally {
        busy = false;
    }
}
function button(text, fn, label = text) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.setAttribute("aria-label", label);
    b.onclick = () => run(fn);
    return b;
}
function markSaved() {
    saved = signature();
    sessionStorage.setItem("spt-saved", saved);
}
function listLabels(items) {
    return items.map((s, i) => new Option(i + 1 + " · " + s.title + (s.hidden ? " (hidden)" : ""), s.id));
}
async function loadPreviews() {
    while (previewsLoading < 2 && previewQueue.length) {
        const node = previewQueue.shift(),
            id = node.dataset.slide;
        if (!node.isConnected) continue;
        const revision = signature();
        previewsLoading++;
        api.get("/previews/" + id, version())
            .then((scene) => {
                if (revision !== signature() || !node.isConnected) return;
                if (previews.size >= 32) previews.delete(previews.keys().next().value);
                previews.set(id, scene);
                display(node, scene);
            })
            .catch(() => {
                /* The slide title is always available when a preview is stale. */
            })
            .finally(() => {
                previewsLoading--;
                loadPreviews();
            });
    }
}
function slideButtons(slides, selected) {
    previewObserver?.disconnect();
    previewQueue = [];
    if (previewRevision !== signature()) {
        previews.clear();
        previewRevision = signature();
    }
    previewObserver = new IntersectionObserver((entries) => {
        for (const entry of entries)
            if (entry.isIntersecting) {
                previewObserver.unobserve(entry.target);
                previewQueue.push(entry.target);
            }
        loadPreviews();
    });
    return slides.map((s, i) => {
        const li = document.createElement("li"),
            label = i + 1 + " · " + s.title + (s.hidden ? " (hidden)" : "");
        const b = button(label, () => switchTo(s.id));
        const thumb = svg("svg", { "aria-hidden": "true", class: "thumb", "data-slide": s.id });
        b.prepend(thumb);
        if (s.id === selected) {
            b.setAttribute("aria-current", "true");
            display(thumb, model.scene);
        } else if (previews.has(s.id)) display(thumb, previews.get(s.id));
        else previewObserver.observe(thumb);
        li.append(b);
        return li;
    });
}
function resetSelection(ids = []) {
    selection.clear();
    for (const id of ids) selection.add(id);
}
function render(next) {
    if (model?.slide.id !== next.slide.id || !next.slide.timeline.tracks.some((t) => t.id === editingTrack))
        editingTrack = null;
    model = next;
    const slide = model.slide;
    resetSelection([...selection].filter((id) => slide.object_ids.includes(id)));
    $("deckHeading").textContent = $("deckTitle").value = model.title;
    const position = model.slides.findIndex((s) => s.id === slide.id);
    $("position").textContent = "Slide " + (position + 1) + " of " + model.slides.length;
    $("slideList").replaceChildren(...slideButtons(model.slides, slide.id));
    $("earlier").disabled = position === 0;
    $("later").disabled = position === model.slides.length - 1;
    $("removeSlide").disabled = model.slides.length <= 1;
    $("undo").disabled = !model.history.undo;
    $("redo").disabled = !model.history.redo;
    $("slideTitle").value = slide.title;
    $("hiddenSlide").checked = slide.hidden;
    $("transition").value = slide.transition.kind;
    $("transitionTime").value = slide.transition.duration;
    $("direction").value = slide.transition.direction || "left";
    $("background").value = hex(model.scene.background.fill, "#ffffff");
    $("notes").value = notesOf(slide.notes);
    const canvas = model.scene.canvas;
    $("canvasW").value = canvas.width;
    $("canvasH").value = canvas.height;
    $("sizeLabel").textContent = canvas.width + " × " + canvas.height + " pt";
    $("linkTarget").replaceChildren(new Option("No link", ""), ...listLabels(model.slides));
    $("objects").replaceChildren(
        ...slide.elements.map((o) => {
            const description =
                o.kind === "text" ? textOf(o.payload).split("\n")[0] : o.accessibility.alt_text;
            return new Option(
                o.name +
                    (description ? " · " + description.slice(0, 42) : "") +
                    (o.locked ? " · locked" : ""),
                o.id,
            );
        }),
    );
    paintSelection();
    renderTracks();
}
function hex(value, fallback) {
    return /^#[a-f\d]{6}$/i.test(value) ? value : fallback;
}
function gridStep() {
    return Math.min(360, Math.max(1, Math.round(numeric("gridStep") || 8)));
}
function redraw() {
    display(surface, model.scene, { selection, gridStep: $("showGrid").checked ? gridStep() : 0 });
}
function paintSelection() {
    redraw();
    for (const opt of $("objects").options) opt.selected = selection.has(opt.value);
    const objects = chosen();
    const o = objects.length === 1 ? objects[0] : null;
    $("count").textContent = selection.size
        ? selection.size + " selected"
        : String(model.slide.elements.length);
    $("objectForm").hidden = !o;
    for (const id of ["arrange", "front", "back"]) $(id).disabled = !selection.size;
    $("deleteObject").disabled = !selection.size || objects.some((i) => i.locked);
    $("addEffect").disabled = !editingTrack && (!o || o.locked);
    if (!o) return;
    $("objectName").value = o.name;
    $("objectLock").checked = o.locked;
    for (const el of $("objectForm").elements)
        el.disabled = o.locked && el.id !== "objectLock" && el.tagName !== "BUTTON";
    for (const [id, key] of [
        ["x", "x"],
        ["y", "y"],
        ["w", "width"],
        ["h", "height"],
    ])
        $(id).value = o.bounds[key];
    $("textRow").hidden = $("fontRow").hidden = o.kind !== "text";
    $("shapeRow").hidden = o.kind !== "shape";
    $("colorRow").hidden = !["text", "shape"].includes(o.kind);
    $("objectText").value = o.kind === "text" ? textOf(o.payload) : "";
    $("shape").value = o.payload.shape || "rectangle";
    const style = model.scene.commands.find((c) => c.id === o.id)?.style || o.style;
    $("color").value = hex(
        o.kind === "text" ? style.color : style.fill,
        o.kind === "text" ? "#172c25" : "#427865",
    );
    $("fontSize").value = style.font_size || 24;
    $("linkTarget").value = o.action?.slide_id || "";
    $("altText").value = o.accessibility.alt_text || "";
}
function renderTracks() {
    const rows = tracks();
    $("addEffect").textContent = editingTrack ? "Save timing" : "Add effect";
    $("effect").disabled = Boolean(editingTrack);
    $("cancelTiming").hidden = !editingTrack;
    $("tracks").replaceChildren(
        ...rows.map((t, i) => {
            const li = document.createElement("li");
            const o = model.slide.elements.find((o) => o.id === t.target_id);
            const line = document.createElement("div");
            line.textContent = i + 1 + ". " + o.name + " · " + t.property + " · " + (t.trigger || "absolute");
            const up = button("↑", () => changeTrack(i, -1), "Move effect earlier");
            const down = button("↓", () => changeTrack(i, 1), "Move effect later");
            up.disabled = i === 0;
            down.disabled = i === rows.length - 1;
            li.append(
                line,
                up,
                down,
                button("Timing", () => {
                    editingTrack = t.id;
                    $("trigger").value = t.trigger || "absolute";
                    $("duration").value = t.duration ?? 1;
                    $("delay").value = t.delay ?? 0;
                    $("addEffect").disabled = false;
                    renderTracks();
                    $("trigger").focus();
                }),
                button("Remove", () => changeTrack(i, 0), "Remove effect"),
            );
            return li;
        }),
    );
}
function draftOperations() {
    const ops = [],
        s = model.slide,
        o = chosen()[0];
    for (const id of drafts) {
        const form = $(id).form;
        if (form && !form.reportValidity()) throw Error("Check the highlighted field.");
    }
    if (drafts.has("deckTitle")) ops.push({ op: "rename_presentation", title: $("deckTitle").value });
    if (drafts.has("canvasW") || drafts.has("canvasH"))
        ops.push({ op: "resize_canvas", width: numeric("canvasW"), height: numeric("canvasH") });
    const props = {};
    if (drafts.has("slideTitle")) props.title = $("slideTitle").value;
    if (drafts.has("hiddenSlide")) props.hidden = $("hiddenSlide").checked;
    if (drafts.has("background")) props.background = { ...s.background, fill: $("background").value };
    if (drafts.has("notes")) props.notes = $("notes").value ? $("notes").value.split("\n") : [];
    if (Object.keys(props).length) ops.push({ op: "update_slide", slide_id: s.id, updates: props });
    if (["transition", "transitionTime", "direction"].some((key) => drafts.has(key))) {
        const kind = $("transition").value;
        ops.push({
            op: "set_transition",
            slide_id: s.id,
            transition: {
                kind,
                duration: kind === "cut" ? 0 : numeric("transitionTime"),
                direction: $("direction").value,
            },
        });
    }
    if (o && $("objectForm").hidden === false) {
        const updates = {};
        if (drafts.has("objectName")) updates.name = $("objectName").value;
        if (["x", "y", "w", "h"].some((key) => drafts.has(key)))
            updates.bounds = { x: numeric("x"), y: numeric("y"), width: numeric("w"), height: numeric("h") };
        if (drafts.has("objectText"))
            ops.push({ op: "set_text", element_id: o.id, text: $("objectText").value });
        if (drafts.has("shape")) updates.payload = { ...o.payload, shape: $("shape").value };
        if (drafts.has("color") || drafts.has("fontSize")) {
            updates.style = { ...o.style };
            if (drafts.has("color")) updates.style[o.kind === "text" ? "color" : "fill"] = $("color").value;
            if (drafts.has("fontSize")) updates.style.font_size = numeric("fontSize");
        }
        if (drafts.has("altText"))
            updates.accessibility = { ...o.accessibility, alt_text: $("altText").value || null };
        if (drafts.has("objectLock")) updates.locked = $("objectLock").checked;
        if (drafts.has("linkTarget"))
            ops.push({
                op: "set_slide_link",
                element_id: o.id,
                target_slide_id: $("linkTarget").value || null,
            });
        if (Object.keys(updates).length)
            ops.push({
                op: "update_element",
                element_id: o.id,
                updates,
                unlock: o.locked && updates.locked === false,
            });
    }
    return ops;
}
async function edit(operations = [], options = {}, ids) {
    const combined = [...draftOperations(), ...operations];
    if (!combined.length && !options.action) return;
    const next = await api.post("/edit", {
        ...version(),
        slide: model.slide.id,
        operations: combined,
        ...options,
    });
    drafts.clear();
    if (ids) resetSelection(ids);
    render(next);
    message("Changes in memory · Save .spt to keep a copy");
}
async function switchTo(id) {
    await edit();
    render(await api.get("/document", { slide: id }));
}
async function setSelection(ids) {
    await edit();
    resetSelection(ids);
    paintSelection();
}
function hook(id, fn) {
    $(id).onclick = () => run(fn);
}
for (const formId of ["deckForm", "slideForm", "notesForm", "objectForm"]) {
    const form = $(formId);
    form.addEventListener("input", (e) => {
        if (e.target.id) drafts.add(e.target.id);
        message("Edits pending");
    });
    form.onsubmit = (e) => {
        e.preventDefault();
        run(() => edit());
    };
}
$("transition").onchange = () => {
    if ($("transition").value !== "cut" && !numeric("transitionTime")) $("transitionTime").value = ".4";
};
$("objects").onchange = () => {
    const ids = [...$("objects").selectedOptions].map((opt) => opt.value);
    run(() => setSelection(ids));
};
async function addSlide(duplicate) {
    await edit(
        [
            {
                op: duplicate ? "duplicate_slide" : "add_slide",
                slide_id: duplicate ? model.slide.id : crypto.randomUUID(),
                index: model.slides.findIndex((s) => s.id === model.slide.id) + 1,
            },
        ],
        { select_added_slide: true },
        [],
    );
}
hook("addSlide", () => addSlide(false));
hook("duplicateSlide", () => addSlide(true));
hook("removeSlide", () => edit([{ op: "remove_slide", slide_id: model.slide.id }], {}, []));
async function reorder(delta) {
    const order = model.slides.map((s) => s.id),
        i = order.indexOf(model.slide.id);
    [order[i], order[i + delta]] = [order[i + delta], order[i]];
    await edit([{ op: "reorder_slides", slide_order: order }]);
}
hook("earlier", () => reorder(-1));
hook("later", () => reorder(1));
function addObject(kind) {
    const id = crypto.randomUUID(),
        canvas = model.scene.canvas;
    const b = {
        x: coord(canvas.width * 0.1),
        y: coord(canvas.height * 0.12),
        width: coord(canvas.width * (kind === "text" ? 0.65 : 0.26)),
        height: coord(canvas.height * 0.22),
    };
    const isText = kind === "text";
    const op = {
        op: "insert_object",
        slide_id: model.slide.id,
        element_id: id,
        kind,
        bounds: b,
        name: (isText ? "Text " : "Shape ") + (model.slide.elements.length + 1),
        text: "Your text",
        style: isText ? {} : { fill: "@accent2" },
    };
    return edit([op], {}, [id]).then(() => {
        if (isText) {
            $("objectText").focus();
            $("objectText").select();
        }
    });
}
hook("insertText", () => addObject("text"));
hook("insertShape", () => addObject("shape"));
hook("insertImage", () => $("imageDialog").showModal());
hook("cancelImage", () => $("imageDialog").close());
$("imageForm").onsubmit = (e) => {
    e.preventDefault();
    run(async () => {
        await edit();
        const file = $("imageFile").files[0];
        const next = await api.upload(
            "/image" + queryString({ ...version(), slide: model.slide.id, alt: $("imageDescription").value }),
            file,
            file.type,
        );
        resetSelection([next.selected_object]);
        render(next);
        $("imageDialog").close();
        $("imageForm").reset();
        message("Image inserted");
    });
};
const arrange = (attrs) =>
    edit([{ op: "arrange_elements", slide_id: model.slide.id, element_ids: [...selection], ...attrs }]);
hook("arrange", () => arrange({ axis: $("axis").value, mode: $("alignment").value }));
hook("front", () => arrange({ mode: "front" }));
hook("back", () => arrange({ mode: "back" }));
$("showGrid").onchange = () => {
    if (model) redraw();
};
$("gridStep").onchange = () => {
    $("gridStep").value = gridStep();
    if (model) redraw();
};
function removeObjects() {
    return edit(
        chosen().map((o) => ({ op: "remove_element", element_id: o.id })),
        {},
        [],
    );
}
hook("deleteObject", removeObjects);
async function history(action) {
    await edit();
    await edit([], { action });
}
hook("undo", () => history("undo"));
hook("redo", () => history("redo"));
async function changeTrack(index, direction) {
    const list = tracks();
    if (direction === 0) list.splice(index, 1);
    else [list[index], list[index + direction]] = [list[index + direction], list[index]];
    await edit([
        {
            op: "set_animation_sequence",
            slide_id: model.slide.id,
            tracks: list.map((t, i) => ({ ...t, order: i })),
        },
    ]);
}
$("animationForm").onsubmit = (e) => {
    e.preventDefault();
    run(() => {
        if (editingTrack) {
            const sequence = tracks().map((t) =>
                t.id === editingTrack
                    ? {
                          ...t,
                          trigger: $("trigger").value,
                          duration: numeric("duration"),
                          delay: numeric("delay"),
                      }
                    : t,
            );
            return edit([{ op: "set_animation_sequence", slide_id: model.slide.id, tracks: sequence }]).then(
                () => {
                    editingTrack = null;
                    renderTracks();
                    $("addEffect").disabled = chosen().length !== 1 || chosen()[0].locked;
                },
            );
        }
        const ending = $("effect").value === "out" ? 0 : 1;
        const orders = tracks();
        return edit([
            {
                op: "add_animation",
                slide_id: model.slide.id,
                track: {
                    target_id: chosen()[0].id,
                    property: "opacity",
                    order: orders.length ? (orders.at(-1).order || 0) + 1 : 0,
                    trigger: $("trigger").value,
                    duration: numeric("duration"),
                    delay: numeric("delay"),
                    keyframes: [
                        { offset: 0, value: 1 - ending },
                        { offset: 1, value: ending },
                    ],
                },
            },
        ]);
    });
};
hook("cancelTiming", () => {
    editingTrack = null;
    renderTracks();
    $("addEffect").disabled = chosen().length !== 1 || chosen()[0].locked;
});
async function save() {
    await edit();
    const { blob, filename } = await api.download("/download", version());
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    markSaved();
    message("Downloaded " + filename);
}
hook("saveDeck", save);
const replaceOK = () =>
    !dirty() || confirm("Replace this deck? Download any changes you want to keep first.");
hook("newDeck", async () => {
    if (!replaceOK()) return;
    const next = await api.post("/new", version());
    drafts.clear();
    resetSelection();
    render(next);
    markSaved();
    message("New presentation");
});
hook("openDeck", () => $("fileOpen").click());
$("fileOpen").onchange = () =>
    run(async () => {
        const file = $("fileOpen").files[0];
        $("fileOpen").value = "";
        if (!file || !replaceOK()) return;
        const next = await api.upload("/open" + queryString(version()), file);
        drafts.clear();
        resetSelection();
        render(next);
        markSaved();
        message("Opened " + file.name);
    });
$("reduce").checked = matchMedia("(prefers-reduced-motion: reduce)").matches;
async function present(current) {
    await edit();
    await api.post("/show/start", {
        ...version(),
        slide: current ? model.slide.id : null,
        reduced_motion: $("reduce").checked,
    });
    sessionStorage.setItem("spt-slide", model.slide.id);
    navigating = true;
    location.assign("/present.html");
}
hook("present", () => present(false));
hook("presentHere", () => present(true));
window.addEventListener("beforeunload", (e) => {
    if (dirty() && !navigating) {
        e.preventDefault();
        e.returnValue = "";
    }
});
function point(e) {
    return new DOMPoint(e.clientX, e.clientY).matrixTransform(surface.getScreenCTM().inverse());
}
surface.onpointerdown = (e) => {
    if (e.button !== 0 || busy || !model) return;
    const id = e.target.closest("[data-object]")?.dataset.object;
    const modified = e.shiftKey || e.ctrlKey || e.metaKey;
    if (drafts.size) {
        run(async () => {
            await edit();
            if (id) await setSelection([id]);
        });
        return;
    }
    if (!id) {
        resetSelection();
        paintSelection();
        return;
    }
    if (modified && selection.has(id)) selection.delete(id);
    else {
        if (!modified && !selection.has(id)) selection.clear();
        selection.add(id);
    }
    paintSelection();
    surface.focus({ preventScroll: true });
    if (!selection.has(id) || chosen().some((o) => o.locked || o.parent_id)) return;
    const nodes = [...surface.querySelectorAll("[data-object]")].filter((n) =>
        selection.has(n.dataset.object),
    );
    drag = {
        pointer: e.pointerId,
        start: point(e),
        base: model.slide.elements.find((o) => o.id === id).bounds,
        nodes: nodes.map((n) => [n, n.getAttribute("transform")]),
        dx: 0,
        dy: 0,
    };
    surface.setPointerCapture(e.pointerId);
};
surface.onpointermove = (e) => {
    if (!drag || drag.pointer !== e.pointerId) return;
    const p = point(e);
    let dx = p.x - drag.start.x,
        dy = p.y - drag.start.y;
    if (!dx && !dy) return;
    if ($("snap").checked) {
        const step = gridStep();
        dx = Math.round((drag.base.x + dx) / step) * step - drag.base.x;
        dy = Math.round((drag.base.y + dy) / step) * step - drag.base.y;
    }
    drag.dx = coord(dx);
    drag.dy = coord(dy);
    for (const [n, t] of drag.nodes)
        n.setAttribute("transform", "translate(" + drag.dx + " " + drag.dy + ") " + t);
};
surface.onpointerup = (e) => {
    if (!drag || drag.pointer !== e.pointerId) return;
    const { dx, dy } = drag;
    drag = null;
    if (dx || dy)
        run(async () => {
            try {
                await arrange({ mode: "move", dx, dy });
            } finally {
                paintSelection();
            }
        });
};
surface.onpointercancel = () => {
    drag = null;
    paintSelection();
};
window.addEventListener("keydown", (e) => {
    const mod = e.ctrlKey || e.metaKey,
        key = e.key.toLowerCase();
    if (mod && key === "s") {
        e.preventDefault();
        run(save);
        return;
    }
    if (e.key === "F5") {
        e.preventDefault();
        run(() => present(e.shiftKey));
        return;
    }
    if (e.target.closest("input,textarea,select,dialog")) return;
    if (mod && ["z", "y"].includes(key)) {
        e.preventDefault();
        run(() => history(key === "y" || e.shiftKey ? "redo" : "undo"));
        return;
    }
    if (e.target !== surface || !selection.size) return;
    if (key === "delete" || key === "backspace") {
        e.preventDefault();
        run(removeObjects);
        return;
    }
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (dir) {
        e.preventDefault();
        const step = e.shiftKey ? 10 : 1;
        run(() => arrange({ mode: "move", dx: dir[0] * step, dy: dir[1] * step }));
    }
});
run(async () => {
    render(await api.get("/document", { slide: sessionStorage.getItem("spt-slide") }));
    if (!saved.startsWith(model.generation + "/")) markSaved();
    message(dirty() ? "Changes in memory · Save .spt to keep a copy" : "Ready");
});
