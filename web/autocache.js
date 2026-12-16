import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "RefPackStudio.AutoCache",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MiniMaxH3ReferenceToVideoAutoCache") return;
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
            });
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
