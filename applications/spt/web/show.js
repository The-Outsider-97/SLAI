import { createClient } from "/api/client.js";
import { byId as $, draw, notesOf, svg } from "./scene.js";

const api = createClient({ slug: "spt" });
const audience = new URLSearchParams(location.search).has("audience");
document.body.classList.toggle("audience", audience);
$("console").hidden = audience;
const screen = $("screen");
let state = null,
    timer = null,
    epoch = 0,
    acting = false;
const view = audience ? "audience" : "presenter";
function paint(frame) {
    state = frame;
    if (frame.idle) {
        screen.replaceChildren();
        $("endMessage").textContent = "Waiting for a presentation";
        if (!audience) location.replace("/");
        return;
    }
    if (!audience) {
        if (frame.slides) {
            $("showSlides").replaceChildren(
                ...frame.slides.map(
                    (s, i) => new Option(i + 1 + " · " + s.title + (s.hidden ? " (hidden)" : ""), s.id),
                ),
            );
            $("showSlides").value = frame.slide_id;
        }
        $("showTitle").textContent = frame.title;
        $("progress").textContent =
            "Slide " + frame.number + " of " + frame.total + " · Cue " + frame.cue + " of " + frame.cue_count;
        $("showNotes").textContent = notesOf(frame.notes);
        for (const action of ["blank", "pause"])
            document
                .querySelector("[data-control=" + action + "]")
                .setAttribute("aria-pressed", String(frame[action === "blank" ? "blank" : "paused"]));
        $("showStatus").textContent = "";
    }
    $("endMessage").textContent = frame.ended && !frame.blank ? "End of presentation" : "";
    if (!("scene" in frame)) return;
    const focused = document.activeElement?.dataset?.object;
    screen.replaceChildren();
    if (!frame.scene) return;
    const { width: w, height: h } = frame.scene.canvas;
    screen.setAttribute("viewBox", [0, 0, w, h].join(" "));
    const contents = svg("svg", {
        x: 0,
        y: 0,
        width: w,
        height: h,
        viewBox: [0, 0, w, h].join(" "),
        overflow: "hidden",
    });
    const incoming = draw(frame.scene, { activate: (id) => control("activate", id) });
    if (frame.transition) {
        const { kind, direction, progress: p } = frame.transition;
        const outgoing = draw(frame.outgoing);
        const v = { left: [-w, 0], right: [w, 0], up: [0, -h], down: [0, h] }[direction];
        const shift = (layer, n) =>
            layer.setAttribute("transform", "translate(" + v[0] * n + " " + v[1] * n + ")");
        if (kind === "fade") incoming.setAttribute("opacity", p);
        if (kind === "push" || kind === "cover") shift(incoming, p - 1);
        if (kind === "push" || kind === "reveal") shift(outgoing, p);
        if (kind === "wipe") {
            const clip = svg("clipPath", { id: "spt-wipe" });
            clip.append(
                svg("rect", {
                    x: v[0] < 0 ? w * (1 - p) : 0,
                    y: v[1] < 0 ? h * (1 - p) : 0,
                    width: v[0] ? w * p : w,
                    height: v[1] ? h * p : h,
                }),
            );
            contents.append(clip);
            incoming.setAttribute("clip-path", "url(#spt-wipe)");
        }
        if (kind === "reveal") contents.append(incoming, outgoing);
        else contents.append(outgoing, incoming);
    } else contents.append(incoming);
    screen.append(contents);
    if (focused)
        screen
            .querySelector('[data-object="' + CSS.escape(focused) + '"][role=link]')
            ?.focus({ preventScroll: true });
}
function schedule() {
    clearTimeout(timer);
    timer = setTimeout(poll, state?.moving ? 40 : 350);
}
async function poll() {
    const current = epoch;
    if (acting) return;
    try {
        const query = { view, show_id: state?.show_id };
        if (state?.show_id && !state.moving)
            Object.assign(query, { since: state.sequence, show_id: state.show_id });
        const frame = await api.get("/show/frame", query);
        if (epoch === current) paint(frame);
    } catch (e) {
        if (epoch === current)
            $(audience ? "endMessage" : "showStatus").textContent = e.friendly || e.message;
    } finally {
        if (epoch === current) schedule();
    }
}
async function control(action, target) {
    if (acting || !state?.show_id) return;
    acting = true;
    ++epoch;
    clearTimeout(timer);
    try {
        const result = await api.post("/show/control", {
            show_id: state.show_id,
            sequence: state.sequence,
            action,
            target,
            view,
        });
        if (!audience && action === "stop") {
            location.replace("/");
            return;
        }
        paint(result);
    } catch (e) {
        $(audience ? "endMessage" : "showStatus").textContent = e.friendly || e.message;
    } finally {
        acting = false;
        schedule();
    }
}
for (const b of document.querySelectorAll("[data-control]")) b.onclick = () => control(b.dataset.control);
$("exit").onclick = () => control("stop");
$("jump").onclick = () => control("jump", $("showSlides").value);
$("full").onclick = () =>
    $("stage")
        .requestFullscreen()
        .catch((e) => {
            $("showStatus").textContent = e.message;
        });
$("stage").onclick = () => control("next");
document.addEventListener("keydown", (e) => {
    if (
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        e.repeat ||
        e.target.closest("select") ||
        (e.target.closest("button,a,[role=link]") && [" ", "Enter"].includes(e.key))
    )
        return;
    const key = e.key.toLowerCase();
    const action = {
        arrowright: "next",
        arrowdown: "next",
        pagedown: "next",
        " ": "next",
        n: "next",
        enter: "next",
        arrowleft: "back",
        arrowup: "back",
        pageup: "back",
        backspace: "back",
        p: "back",
        b: "blank",
        ".": "blank",
        escape: "stop",
    }[key];
    if (action) {
        e.preventDefault();
        control(action);
    }
});
poll();
