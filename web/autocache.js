import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { migratePrevisSelectors } from "./migrate_previs_selector.js";

const modeHints = {
    OFF: "Native H3. SAMPLER and SIGMAS use native_sampler and native_sigmas.",
    BLUR: "Video 1 · latent blur. Adjust Previs strength and Blur factor.",
    SMOOTH: "Video 1 · RGB smoothing. Adjust Previs strength and Smooth radius.",
    NOISE: "Video 1 · latent noise. Adjust Previs strength and Noise seed.",
    SPATIAL_ONLY: "Video 1 · adjust Previs strength for the Qwen presentation.",
    MUNDO: "Width, height and length set the output. Mundo Previs guides the first 124 frames at 24 fps.",
};

function branchSource(node) {
    const index = node.inputs?.findIndex(slot => slot.name === "previs_source") ?? -1;
    const branch = index >= 0 && node.graph ? node.getInputNode(index) : null;
    if (branch?.type !== "BranchNode") return null;
    const selected = branch.widgets?.find(w => w.name === "branch")?.value;
    const slot = branch.inputs.findIndex(s => s.name.startsWith("autogrow.") && (s.label ?? s.localized_name) === selected);
    return slot < 0 ? null : branch.getInputNode(slot)?.widgets?.find(w => w.name === "value")?.value;
}

function updateMode(node) {
    const controls = new Map((node.widgets ?? []).map(w => [w.name, w]));
    const index = node.inputs?.findIndex(s => s.name === "previs_mode") ?? -1;
    const connected = index >= 0 && node.inputs[index].link != null;
    const source = branchSource(node);
    const localMode = controls.get("previs_mode");
    const mode = source === "Mundo" ? "MUNDO" : source && localMode?.value === "MUNDO" ? "OFF" : localMode?.value;
    const wired = connected && source !== "Mundo";
    node.refpackSource = source;
    if (localMode) {
        localMode.hidden = source === "Mundo";
        if (source && Array.isArray(localMode.options?.values)) {
            node.refpackModeChoices ??= localMode.options.values;
            localMode.options.values = node.refpackModeChoices.filter(value => value !== "MUNDO");
            if (source !== "Mundo" && localMode.value === "MUNDO") localMode.value = "OFF";
        } else if (!source && node.refpackModeChoices) {
            localMode.options.values = node.refpackModeChoices;
            delete node.refpackModeChoices;
        }
    }
    const mundo = mode === "MUNDO";
    const scenePictures = mundo || node.inputs?.some(s => s.name === "mundo_data" && s.link != null);
    const active = {
        previs_strength: !mundo && mode !== "OFF", blur_factor: mode === "BLUR",
        noise_seed: mode === "NOISE", smooth_radius: mode === "SMOOTH",
        mundo_lora: mundo, mundo_strength: mundo,
        ref_image_size: !mundo, control_after_generate: mode === "NOISE",
    };
    for (const [name, on] of Object.entries(active)) {
        const w = controls.get(name);
        if (w) w.hidden = !wired && !on;
    }
    const refSize = controls.get("ref_image_size");
    if (refSize) refSize.label = "Reference photo size";
    for (const slot of node.inputs ?? []) {
        const name = slot.name.split(".").at(-1);
        if (name === "mundo_data") {
            slot.label = !wired && !mundo ? "MUNDO_DATA (Mundo only)" : "MUNDO_DATA";
        } else if (name === "ref_video_0") {
            slot.label = !wired && mundo ? "Mundo Previs (ref_video_0)" : name;
        } else if (/^ref_image_\d+$/.test(name)) {
            const picture = Number(name.split("_").at(-1)) + 1;
            slot.label = scenePictures ? `Picture ${picture} (${name})` : name;
        } else if (/^(audio_vae|native_sampler|native_sigmas|ref_video_\d+|ref_video_audio_\d+|ref_audio_\d+)$/.test(name)) {
            slot.label = !wired && mundo ? `${name} (native only)` : name;
        }
    }
    if (node.refpackCacheStatus) {
        node.refpackCacheStatus.value = wired ? "Previs mode supplied by a connection." : (modeHints[mode] ?? "");
    }
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "RefPackStudio.AutoCache",
    beforeConfigureGraph(graph) {
        migratePrevisSelectors(graph);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MiniMaxH3ReferenceToVideoAutoCache") return;
        const draw = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (...args) {
            if (this.refpackSource !== branchSource(this)) updateMode(this);
            return draw?.apply(this, args);
        };
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            const status = document.createElement("textarea");
            status.readOnly = true;
            status.value = "Cache Status: waiting for execution";
            status.style.cssText = "width:100%;height:90px;resize:vertical;box-sizing:border-box";
            this.refpackCacheStatus = status;
            this.addDOMWidget("cache_status", "text", status, { serialize: false });
            this.addWidget("button", "Clear Cache", null, async () => {
                try {
                    const response = await api.fetchApi("/refpack_studio/clear_cache", { method: "POST" });
                    status.value = response.ok ? "Cache cleared; next execution will rebuild it" : "Could not clear cache";
                } catch (error) {
                    status.value = "Could not clear cache: " + error.message;
                }
                this.setDirtyCanvas(true, true);
            }, { serialize: false });
            const mode = this.widgets.find(w => w.name === "previs_mode");
            if (mode) {
                const changed = mode.callback;
                const node = this;
                mode.callback = function (...args) {
                    const result = changed?.apply(this, args);
                    updateMode(node);
                    return result;
                };
            }
            updateMode(this);
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            // Older workflows may serialize the status/button placeholders after noise_seed.
            const lora = this.widgets?.find(w => w.name === "mundo_lora");
            const strength = this.widgets?.find(w => w.name === "mundo_strength");
            if (lora && !lora.value) lora.value = lora.options?.values?.[0];
            if (strength && (typeof strength.value !== "number" || !Number.isFinite(strength.value))) strength.value = 1;
            updateMode(this);
            return result;
        };
        const connected = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (type, slot, ...args) {
            const result = connected?.call(this, type, slot, ...args);
            if (type === 1 && ["previs_mode", "previs_source", "mundo_data"].includes(this.inputs?.[slot]?.name)) updateMode(this);
            return result;
        };
        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            executed?.apply(this, arguments);
            const status = this.refpackCacheStatus;
            if (status && message?.text?.[0]) status.value = message.text[0];
            this.setDirtyCanvas(true, true);
        };
    },
});
