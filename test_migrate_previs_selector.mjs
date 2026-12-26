import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = await readFile(new URL("./web/migrate_previs_selector.js", import.meta.url), "utf8");
const { migratePrevisSelectors } = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));
for (const version of [0.4, 1]) {
    test(`restore the Studio Branch and its three routes in workflow ${version}`, () => {
        const nodes = [
            { id: 751, type: "H3PrevisSelector", pos: [100, 50], widgets_values: ["Mundo", "BLUR"] },
            { id: 752, type: "SetNode", inputs: [{ name: "BOOLEAN", link: 7 }] },
            { id: 801, type: "ComfySwitchNode", inputs: [{ name: "switch", link: 8 }] },
            { id: 614, type: "MiniMaxH3ReferenceToVideoAutoCache", widgets_values: [], inputs: [{ name: "previs_mode", link: 9 }] }
        ];
        const links = [[7, 751, 0, 752, 0, "BOOLEAN"], [8, 751, 1, 801, 0, "BOOLEAN"], [9, 751, 2, 614, 0, "COMBO"]];
        const graph = { version, nodes, state: {}, links: version === 0.4 ? links :
            links.map(([id, origin_id, origin_slot, target_id, target_slot, type]) =>
                ({ id, origin_id, origin_slot, target_id, target_slot, type })) };
        migratePrevisSelectors(graph);
        assert.equal(nodes[0].type, "BranchNode");
        assert.deepEqual(nodes[0].widgets_values, ["Mundo", ["Clay", "WorldRender", "Mundo"]]);
        assert.deepEqual(nodes[0].inputs.slice(1, 4).map(s => s.label), ["Clay", "WorldRender", "Mundo"]);
        assert.equal(nodes[3].inputs[1].name, "previs_source");
        assert.equal(nodes[3].widgets_values[6], "BLUR");
        for (const l of graph.links) {
            const [id, src, slot, dst, end] = Array.isArray(l) ? l : [l.id, l.origin_id, l.origin_slot, l.target_id, l.target_slot];
            const n = nodes.find(n => n.id === src);
            assert.ok(n.outputs[slot].links.includes(id));
            assert.equal(nodes.find(n => n.id === dst).inputs[end].link, id);
            if (id === 7 || id === 8) assert.equal(n.widgets_values[1], id === 7 ? "WorldRender" : "Mundo");
        }
        const snapshot = JSON.stringify(graph);
        migratePrevisSelectors(graph);
        assert.equal(JSON.stringify(graph), snapshot);
    });
}
