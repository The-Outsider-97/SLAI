// Both screens draw the same compiled native scene. Document strings become text nodes.
const NS = "http://www.w3.org/2000/svg";
export function svg(tag, attributes = {}) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
}
export const byId = (id) => document.getElementById(id);
export const textOf = (payload) =>
    (payload.paragraphs || []).map((p) => (p.runs || []).map((r) => r.text || "").join("")).join("\n");
export const notesOf = (notes) => notes.map((n) => (typeof n === "string" ? n : (n?.text ?? ""))).join("\n");
export function color(value, fallback) {
    return typeof value === "string" && /^#(?:[\da-f]{3}|[\da-f]{4}|[\da-f]{6}|[\da-f]{8})$/i.test(value)
        ? value
        : fallback;
}
function foreignBox(width, height, child) {
    const box = svg("foreignObject", { width, height });
    box.append(child);
    return box;
}
function placeholder(c) {
    const label = document.createElement("div");
    label.className = "slide-placeholder";
    label.textContent = c.accessibility.alt_text || c.kind;
    return foreignBox(c.bounds.width, c.bounds.height, label);
}
function styleText(node, style = {}) {
    if (Number.isFinite(style.font_size) && style.font_size > 0) node.style.fontSize = style.font_size + "px";
    if (style.color) node.style.color = color(style.color, "#172c25");
    if (style.bold === true) node.style.fontWeight = "bold";
    if (style.italic === true) node.style.fontStyle = "italic";
    if (["left", "center", "right", "justify"].includes(style.align)) node.style.textAlign = style.align;
}
function content(c) {
    const { width, height } = c.bounds;
    const { payload, style } = c;
    if (c.kind === "text") {
        const body = document.createElement("div");
        body.className = "slide-text";
        styleText(body, style);
        for (const paragraph of payload.paragraphs) {
            const p = document.createElement("p");
            styleText(p, paragraph.style);
            for (const run of paragraph.runs || []) {
                const span = document.createElement("span");
                styleText(span, run.style);
                span.textContent = run.text;
                p.append(span);
            }
            body.append(p);
        }
        return foreignBox(width, height, body);
    }
    if (c.kind === "shape") {
        const paints = { fill: color(style.fill, "#427865"), stroke: color(style.stroke, "none") };
        if (payload.shape === "ellipse")
            return svg("ellipse", {
                cx: width / 2,
                cy: height / 2,
                rx: width / 2,
                ry: height / 2,
                ...paints,
            });
        if (payload.shape === "triangle")
            return svg("polygon", {
                points: [width / 2 + ",0", width + "," + height, "0," + height].join(" "),
                ...paints,
            });
        if (!payload.shape || payload.shape === "rectangle") return svg("rect", { width, height, ...paints });
    }
    if (c.kind === "image" && /^sha256-[a-f\d]{64}$/.test(payload.asset_id)) {
        const fit = { cover: "xMidYMid slice", stretch: "none", contain: "xMidYMid meet" };
        const node = svg("image", {
            width,
            height,
            href: "/api/images/" + payload.asset_id,
            preserveAspectRatio: fit[payload.fit] || "xMidYMid meet",
        });
        node.addEventListener("error", () => node.replaceWith(placeholder(c)), { once: true });
        return node;
    }
    if (c.kind === "table") {
        const table = document.createElement("table");
        table.className = "slide-table";
        for (const row of payload.rows) {
            const tr = table.insertRow();
            for (const value of row)
                tr.insertCell().textContent = typeof value === "object" ? value?.text || "" : String(value);
        }
        return foreignBox(width, height, table);
    }
    return placeholder(c);
}

export function draw(scene, { selection, activate, gridStep } = {}) {
    const layer = svg("g");
    layer.append(
        svg("rect", {
            width: scene.canvas.width,
            height: scene.canvas.height,
            fill: color(scene.background.fill, "#ffffff"),
        }),
    );
    if (selection && gridStep) {
        const pattern = svg("pattern", {
            id: "spt-grid",
            width: gridStep,
            height: gridStep,
            patternUnits: "userSpaceOnUse",
        });
        pattern.append(svg("circle", { cx: 1, cy: 1, r: 0.9, fill: "#517063" }));
        layer.append(
            pattern,
            svg("rect", {
                width: scene.canvas.width,
                height: scene.canvas.height,
                fill: "url(#spt-grid)",
                opacity: 0.4,
                "pointer-events": "none",
            }),
        );
    }
    for (const c of scene.commands) {
        const { x, y, width, height } = c.bounds;
        const t = c.transform;
        const transforms = [
            "translate(" + x + " " + y + ")",
            "rotate(" + t.rotation + ")",
            "skewX(" + t.skew_x + ")",
            "skewY(" + t.skew_y + ")",
            "scale(" + t.scale_x + " " + t.scale_y + ")",
        ];
        const opacity = Number.isFinite(c.style.opacity) ? Math.min(1, Math.max(0, c.style.opacity)) : 1;
        const node = svg("g", { transform: transforms.join(" "), "data-object": c.id });
        const hit = svg("rect", { width, height, fill: "transparent" });
        const body = svg("g", { opacity });
        body.append(content(c));
        node.append(hit, body);
        if (selection) {
            node.classList.add("object-hit");
            if (selection.has(c.id)) node.append(svg("rect", { width, height, class: "selection" }));
        } else if (activate && c.action && opacity > 0) {
            node.classList.add("show-link");
            node.setAttribute("role", "link");
            node.setAttribute("tabindex", "0");
            node.setAttribute(
                "aria-label",
                c.accessibility.alt_text ||
                    (c.kind === "text" && textOf(c.payload)) ||
                    c.name ||
                    "Go to linked slide",
            );
            node.addEventListener("click", (e) => {
                e.stopPropagation();
                activate(c.id);
            });
            node.addEventListener("keydown", (e) => {
                if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    e.stopPropagation();
                    activate(c.id);
                }
            });
        } else {
            node.setAttribute("pointer-events", "none");
        }
        layer.append(node);
    }
    return layer;
}

export function display(surface, scene, options = {}) {
    surface.setAttribute("viewBox", [0, 0, scene.canvas.width, scene.canvas.height].join(" "));
    surface.replaceChildren(draw(scene, options));
}
