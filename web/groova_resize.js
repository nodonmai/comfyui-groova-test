// Original portions: MIT (see LICENSE-MIT).
// Unified/INT8 integration additions: GPL-3.0-only as part of the combined pack
// (see LICENSE and NOTICE).

import { app } from "../../scripts/app.js";

// Makes the multiline prompt / lyrics / ABC boxes of the GroovaMusic nodes resizable
// by dragging their bottom-right corner, and persists each custom height in
// node.properties.groova_text_heights so it survives workflow save/load.

const NODE_TYPES = new Set(["GroovaMusicTestGenerate", "GroovaMusicTestGenerateABC"]);
const FIELD_NAMES = new Set(["style_prompt", "lyrics", "abc"]);
const COMPUTED_EXTRA = 20; // widget.computedHeight = textarea height + label/margins
const MIN_COMPUTED = 80;

let activeDrag = null;

function findOwner(widgetId) {
  const nodes = app.graph?._nodes ?? [];
  for (const node of nodes) {
    if (!NODE_TYPES.has(node.type)) continue;
    const widget = node.widgets?.find((w) => w.id === widgetId && FIELD_NAMES.has(w.name));
    if (widget) return { node, widget };
  }
  return null;
}

function getTextareaForWidget(widget) {
  if (!widget?.id) return null;
  const wrap = document.querySelector(`.dom-widget[data-widget-id="${widget.id}"]`);
  return wrap ? wrap.querySelector("textarea") : null;
}

function applyWidgetHeight(node, widget, computedHeight, persist) {
  const h = Math.max(MIN_COMPUTED, Math.round(Number(computedHeight) || 0));
  widget.options = widget.options || {};
  widget.options.getHeight = () => `${h}px`;
  widget.computedHeight = h;

  const textarea = getTextareaForWidget(widget);
  if (textarea) {
    textarea.style.height = "";
    textarea.style.minHeight = "";
    textarea.style.maxHeight = "";
    textarea.style.resize = "vertical";
  }
  try {
    node.arrange?.();
  } catch (e) {
    console.warn("GroovaMusic resize: arrange failed", e);
  }
  node.setDirtyCanvas?.(true, true);
  app.canvas?.setDirty?.(true, true);

  if (persist) {
    node.properties = node.properties || {};
    node.properties.groova_text_heights = {
      ...(node.properties.groova_text_heights || {}),
      [widget.name]: h,
    };
    app.graph?.setDirtyCanvas?.(true, true);
  }
}

function restoreNodeHeights(node) {
  if (!node || !NODE_TYPES.has(node.type)) return;
  const saved = node.properties?.groova_text_heights;
  if (!saved || typeof saved !== "object") return;
  let changed = false;
  for (const widget of node.widgets ?? []) {
    if (!FIELD_NAMES.has(widget.name)) continue;
    const h = Number(saved[widget.name]);
    if (Number.isFinite(h) && h >= MIN_COMPUTED) {
      widget.options = widget.options || {};
      widget.options.getHeight = () => `${Math.round(h)}px`;
      widget.computedHeight = Math.round(h);
      changed = true;
    }
  }
  if (changed) {
    try {
      node.arrange?.();
    } catch (e) {
      // ignore
    }
    node.setDirtyCanvas?.(true, true);
    app.canvas?.setDirty?.(true, true);
  }
}

function onPointerOver(event) {
  const target = event.target;
  if (!(target instanceof HTMLTextAreaElement)) return;
  if (!target.classList.contains("comfy-multiline-input")) return;
  const wrap = target.closest(".dom-widget");
  const widgetId = wrap?.dataset?.widgetId;
  if (!widgetId) return;
  const owner = findOwner(widgetId);
  if (!owner) return;
  target.style.resize = "vertical";
}

function onPointerDown(event) {
  const target = event.target;
  if (!(target instanceof HTMLTextAreaElement)) return;
  if (!target.classList.contains("comfy-multiline-input")) return;
  const wrap = target.closest(".dom-widget");
  const widgetId = wrap?.dataset?.widgetId;
  if (!widgetId) return;
  const owner = findOwner(widgetId);
  if (!owner) return;
  target.style.resize = "vertical";
  activeDrag = {
    textarea: target,
    node: owner.node,
    widget: owner.widget,
    startHeight: target.offsetHeight,
  };
}

function onPointerUp() {
  if (!activeDrag) return;
  const drag = activeDrag;
  activeDrag = null;
  const textarea = drag.textarea;
  if (!textarea || !textarea.isConnected) return;

  const wrap = textarea.closest(".dom-widget");
  const wrapperHeight = wrap ? wrap.offsetHeight : drag.startHeight;
  const newHeight = textarea.offsetHeight;
  const inlineHeight = textarea.style.height;
  if (Math.abs(newHeight - wrapperHeight) < 1 && !inlineHeight) return;

  const computed = Math.max(MIN_COMPUTED, Math.round(newHeight + COMPUTED_EXTRA));
  applyWidgetHeight(drag.node, drag.widget, computed, true);
}

app.registerExtension({
  name: "groova.resizableTextInputs",
  async setup() {
    document.addEventListener("pointerover", onPointerOver, true);
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("pointerup", onPointerUp, true);
  },
  async nodeCreated(node) {
    if (!NODE_TYPES.has(node.type)) return;
    setTimeout(() => restoreNodeHeights(node), 0);
  },
  async loadedGraphNode(node) {
    restoreNodeHeights(node);
    setTimeout(() => restoreNodeHeights(node), 0);
  },
});
