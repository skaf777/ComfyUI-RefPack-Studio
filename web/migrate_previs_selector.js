// Upgrade Studio workflows saved while the three-way selector was a custom node.
// Keep the selector id and existing link ids so other nodes keep their connections.
export function migratePrevisSelectors(graph) {
    if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return;
    const sources = ["Clay", "WorldRender", "Mundo"];
    const old = graph.nodes.filter(n => n.type === "H3PrevisSelector");
    if (!old.length) return;
    const modern = graph.version === 1 || graph.links.some(l => !Array.isArray(l));
    const nodeById = new Map(graph.nodes.map(n => [String(n.id), n]));
    let nodeId = Math.max(0, graph.last_node_id ?? 0, graph.state?.lastNodeId ?? 0,
        ...graph.nodes.map(n => Number(n.id) || 0));
    let linkId = Math.max(0, graph.last_link_id ?? 0, graph.state?.lastLinkId ?? 0,
        ...graph.links.map(l => Number(Array.isArray(l) ? l[0] : l.id)));
    const input = (name, type, widget = false) => ({
        name, type, link: null, ...(widget ? { widget: { name } } : {})
    });
    const output = (name, type) => ({ name, type, links: [] });
    function connect(src, dst, slot) {
        const type = src.outputs[0].type;
        const id = ++linkId;
        graph.links.push(modern
            ? { id, origin_id: src.id, origin_slot: 0, target_id: dst.id, target_slot: slot, type }
            : [id, src.id, 0, dst.id, slot, type]);
        dst.inputs[slot].link = id;
        src.outputs[0].links.push(id);
    }
    for (const node of old) {
        const outgoing = graph.links.filter(l => String(Array.isArray(l) ? l[1] : l.origin_id) === String(node.id));
        const ports = outgoing.map(l => {
            const [id, , slot, dest, target] = Array.isArray(l) ? l : [l.id, l.origin_id, l.origin_slot, l.target_id, l.target_slot];
            return { l, id, slot, dst: nodeById.get(String(dest)), target };
        });
        // Only migrate the original Studio wiring. A locally repurposed selector
        // may drive a different COMBO type or take its settings from other nodes.
        if (node.inputs?.some(s => s.link != null) || ports.some(p => !p.dst ||
            (p.slot === 2 && (p.dst.type !== "MiniMaxH3ReferenceToVideoAutoCache" ||
            p.dst.inputs?.[p.target]?.name !== "previs_mode" || p.dst.inputs.some(s => s.name === "previs_source" && s.link != null))))) continue;
        const saved = node.widgets_values_named ?? {};
        const chosen = saved.source ?? node.widgets_values?.[0];
        const selected = sources.includes(chosen) ? chosen : "Clay";
        const filter = saved.native_filter ?? node.widgets_values?.[1] ?? "OFF";
        function helper(type, title, pos, inputs, outputs, values) {
            const n = { id: ++nodeId, type, title, pos, size: [220, 100], flags: { collapsed: true },
                order: graph.nodes.length, mode: 0, properties: { "Node name for S&R": type },
                inputs, outputs, widgets_values: Object.values(values), widgets_values_named: values };
            graph.nodes.push(n);
            return n;
        }
        node.type = "BranchNode";
        node.properties = { ...node.properties, "Node name for S&R": "BranchNode", cnr_id: "comfy-core" };
        node.inputs = [input("autogrow", "COMFY_AUTOGROW_V3"),
            ...sources.map((label, i) => ({ ...input("autogrow.branch" + i, "STRING"), label, shape: 7 })),
            { ...input("autogrow.branch3", "STRING"), shape: 7 }, input("branch", "STRING", true)];
        node.outputs = [output("output", "STRING")];
        node.widgets_values = [selected, sources];
        node.widgets_values_named = { branch: selected, branch_names: sources };
        const [x, y] = node.pos;
        for (const [i, value] of sources.entries()) {
            const n = helper("PrimitiveString", value, [x - 190, y + 56 * i], [input("value", "STRING", true)],
                [output("STRING", "STRING")], { value });
            connect(n, node, i + 1);
        }
        const flags = ["WorldRender", "Mundo"].map((value, i) => {
            const cmp = helper("StringCompare", value + "?", [x + 340, y + 110 + 55 * i],
                [input("string_a", "STRING", true), input("string_b", "STRING", true), input("mode", "COMBO", true), input("case_sensitive", "BOOLEAN", true)],
                [output("BOOLEAN", "BOOLEAN")], { string_a: "", string_b: value, mode: "Equal", case_sensitive: true });
            connect(node, cmp, 0);
            return cmp;
        });
        for (const { l, id, slot, dst, target } of ports) {
            const src = slot === 2 ? node : flags[slot];
            let end = target;
            if (slot === 2) {
                end = dst.inputs.findIndex(s => s.name === "previs_source");
                if (end < 0) end = dst.inputs.push(input("previs_source", "STRING")) - 1;
                dst.inputs[target].link = null;
                dst.inputs[end].link = id;
                if (Array.isArray(dst.widgets_values)) dst.widgets_values[6] = filter;
                if (dst.widgets_values_named) dst.widgets_values_named.previs_mode = filter;
            }
            src.outputs[0].links.push(id);
            const type = src.outputs[0].type;
            if (Array.isArray(l)) { l[1] = src.id; l[2] = 0; l[4] = end; l[5] = type; }
            else Object.assign(l, { origin_id: src.id, origin_slot: 0, target_slot: end, type });
        }
    }
    if (modern && graph.state) Object.assign(graph.state, { lastNodeId: nodeId, lastLinkId: linkId });
    else Object.assign(graph, { last_node_id: nodeId, last_link_id: linkId });
}
