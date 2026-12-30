import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const title = "RefPack Prompt";
const openTag = "[TAKE PACKET JSON]";
const closeTag = "[/TAKE PACKET JSON]";

function describePrompt(text) {
    const start = text.indexOf(openTag);
    let json = text.trim();
    if (start >= 0) {
        const end = text.indexOf(closeTag, start + openTag.length);
        if (end < 0) return { info: "Блок TAKE PACKET JSON не закончен." };
        if (text.indexOf(openTag, start + openTag.length) >= 0) {
            return { info: "Найдено несколько дублей. Вставьте один рефпак." };
        }
        json = text.slice(start + openTag.length, end);
    } else if (!json.startsWith("{")) {
        return { info: json ? "В тексте нет блока TAKE PACKET JSON." : "Рефпак ещё не загружен." };
    }

    let packet;
    try {
        packet = JSON.parse(json);
    } catch {
        return { info: "Ошибка в TAKE PACKET JSON. Проверьте текст пакета." };
    }

    const { scene_id, shot_id, take_id, duration_s } = packet ?? {};
    const take = typeof take_id === "string" ? take_id : "";
    const shot = typeof shot_id === "string" ? shot_id : "";
    const takeNumber = take.match(/(?:^|-)t(\d+)$/i)?.[1];
    const heading = [
        shot && `Кадр ${shot.replace(/^shot-/i, "")}`,
        takeNumber ? `Дубль ${takeNumber}` : take,
    ].filter(Boolean).join(" · ");
    const info = [
        scene_id, take || "Нет take_id", Number.isFinite(duration_s) && `${duration_s} с`,
    ].filter(Boolean).join(" · ");

    const entries = packet?.resolved_spatial_scene?.characters ?? packet?.characters;
    let cast = "Нет данных о персонажах";
    if (Array.isArray(entries)) {
        const names = entries
            .filter(c => c && c.present_in_take !== false && (c.subject_type ?? "HUMAN") !== "OBJECT")
            .map(c => [c.picture, c.name || c.char_id].filter(Boolean).join(" "))
            .filter(Boolean);
        cast = names.join(" · ") || "Нет персонажей в дубле";
    }
    return { heading, info, cast, entries };
}

function dialoguePreview(text, entries) {
    const beforePacket = text.split(openTag, 1)[0];
    const take = beforePacket.split("[TAKE PROMPT]").at(-1);
    const lines = take.split(/\r?\n/).map(line => line.trim());
    const previews = [];
    let speaker = "";
    for (let i = 0; i < lines.length; i++) {
        const who = lines[i].match(/^SPEAKER\s*:\s*(.*)$/i);
        if (who) {
            const label = who[1].replace(/\.$/, "").trim();
            const picture = label.match(/^<Picture \d+>/i)?.[0];
            const named = picture && label.slice(picture.length).replace(/^[\s—–:-]+/, "");
            const character = picture && Array.isArray(entries) && entries.find(c => c?.picture === picture && c.subject_type !== "OBJECT");
            speaker = named || character?.name || label;
            continue;
        }
        const dialogue = lines[i].match(/^DIALOGUE(?:\s*\|.*?)?\s*:(?=\s|["«“]|$)\s*(.*)$/i);
        if (!dialogue) continue;
        // SceneForge also exports the quotation on the line after the timing.
        const next = lines[i + 1] ?? "";
        const content = dialogue[1] || (/^["«“]/.test(next) ? next : "");
        if (/^(?:none|no dialogue|нет реплик)[.!]?$/i.test(content)) continue;
        const quote = content.replace(/^["«“]|["»”]$/g, "").trim();
        if (!quote) continue;
        const words = quote.split(/\s+/);
        const short = words.length > 2 ? words.slice(0, 2).join(" ").replace(/[.,;:…]+$/, "") + "…" : quote;
        previews.push({ label: `${speaker || "Реплика"} — «${short}»`, quote });
    }
    return previews;
}

const forge = (action, body) => post(`forge/${action}`, body);

async function post(path, body = {}) {
    const response = await api.fetchApi(`/refpack_studio/${path}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Ошибка ${response.status}`);
    return data;
}

// The packet itself names its take, so a pasted take is counted as well.
function takeOf(text) {
    const start = String(text).indexOf(openTag);
    const end = String(text).indexOf(closeTag, start);
    if (start < 0 || end < 0) return null;
    try {
        const { project_id, scene_id, take_id } = JSON.parse(text.slice(start + openTag.length, end));
        return project_id && scene_id && take_id ? { project_id, scene_id, take_id } : null;
    } catch {
        return null;
    }
}

function reportLaunch(output, promptId) {
    if (!promptId) return;
    const takes = new Map();
    for (const entry of Object.values(output ?? {})) {
        const take = entry?.class_type === "RefPackStudioPrompt" ? takeOf(entry.inputs?.prompt) : null;
        if (take) takes.set(JSON.stringify(take), take);
    }
    for (const take of takes.values()) {
        forge("launched", { ...take, prompt_id: promptId }).catch(error =>
            app.extensionManager?.toast?.add?.({ severity: "warn", summary: "Кузня не записала запуск", detail: error.message, life: 6000 }));
    }
}

app.registerExtension({
    name: "RefPackStudio.Prompt",
    setup() {
        // Counts every accepted launch: the node button, Run and its hotkey.
        const queuePrompt = api.queuePrompt;
        api.queuePrompt = async function (...args) {
            const result = await queuePrompt.apply(this, args);
            try { reportLaunch(args[1]?.output, result?.prompt_id); } catch (error) { console.warn("RefPack Prompt:", error); }
            return result;
        };
    },
    nodeCreated(node) {
        if (node.comfyClass !== "RefPackStudioPrompt") return;
        const prompt = node.widgets.find(w => w.name === "prompt");
        const panel = document.createElement("div");
        panel.style.cssText = "box-sizing:border-box;overflow:auto;color:var(--input-text);font:13px/1.45 sans-serif;overflow-wrap:anywhere";
        function button(label) {
            const element = document.createElement("button");
            element.type = "button";
            element.textContent = label;
            element.style.cssText = "cursor:pointer;padding:4px 12px;border:1px solid var(--border-color);border-radius:5px;background:var(--comfy-input-bg);color:inherit";
            return element;
        }
        const next = button("Следующий дубль");
        const run = button("Генерация");
        const paste = button("Загрузить из буфера");
        const buttons = document.createElement("div");
        buttons.style.cssText = "display:flex;flex-wrap:wrap;gap:6px";
        const address = button("Адрес Кузни");
        buttons.append(next, run, paste, address);
        const addressRow = document.createElement("div");
        addressRow.style.cssText = "display:none;gap:6px;margin-top:6px";
        const addressField = document.createElement("input");
        addressField.type = "text";
        addressField.placeholder = "192.168.1.10";
        addressField.setAttribute("aria-label", "Адрес Кузни");
        addressField.style.cssText = "flex:1;min-width:0;padding:4px 8px;border:1px solid var(--border-color);border-radius:5px;background:var(--comfy-input-bg);color:inherit";
        const find = button("Найти");
        const save = button("Сохранить");
        addressRow.append(addressField, find, save);
        const info = document.createElement("div");
        info.style.cssText = "margin-top:5px;font-weight:600";
        const cast = document.createElement("div");
        const speech = document.createElement("div");
        speech.style.fontStyle = "italic";
        const notice = document.createElement("div");
        notice.setAttribute("role", "status");
        const pasteField = document.createElement("textarea");
        pasteField.hidden = true;
        pasteField.rows = 1;
        pasteField.placeholder = "Вставьте текст рефпака";
        pasteField.setAttribute("aria-label", pasteField.placeholder);
        pasteField.style.cssText = "width:100%;box-sizing:border-box;resize:none";
        panel.append(buttons, addressRow, notice, pasteField, info, speech, cast);
        node.addDOMWidget("take_info", "refpack_info", panel, {
            serialize: false, getMinHeight: () => 160, getMaxHeight: () => 160,
        });
        node.setSize([Math.max(node.size[0], 470), Math.max(node.size[1], 378)]);

        let lastText;
        let readAttempt = 0;
        function refresh() {
            const text = prompt.value ?? "";
            if (text === lastText) return;
            lastText = text;
            readAttempt++;
            pasteField.hidden = true;
            const summary = describePrompt(text);
            node.title = summary.heading ? `${title} · ${summary.heading}` : title;
            info.textContent = summary.info;
            cast.textContent = summary.cast ?? "";
            speech.replaceChildren();
            for (const { label, quote } of dialoguePreview(text, summary.entries)) {
                const line = document.createElement("div");
                line.textContent = label;
                line.title = quote;
                speech.append(line);
            }
            notice.textContent = "";
            node.setDirtyCanvas(true, true);
        }
        const changed = prompt.callback;
        prompt.callback = function (...args) {
            const result = changed?.apply(this, args);
            refresh();
            return result;
        };
        const configured = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            lastText = undefined;
            refresh();
            return result;
        };
        function replacePrompt(text) {
            if (!text.trim()) {
                notice.textContent = "В буфере нет текста.";
                return;
            }
            notice.textContent = "";
            pasteField.hidden = true;
            if (text === prompt.value) return;
            node.graph?.beforeChange?.();
            prompt.value = text;
            refresh();
            node.graph?.afterChange?.();
        }
        pasteField.addEventListener("paste", event => {
            event.preventDefault();
            event.stopPropagation();
            readAttempt++;
            replacePrompt(event.clipboardData?.getData("text/plain") ?? "");
        });
        next.addEventListener("click", async () => {
            next.disabled = run.disabled = paste.disabled = true;
            next.style.opacity = run.style.opacity = paste.style.opacity = "0.5";
            const started = Date.now();
            let message;
            try {
                const { target, rev } = await forge("next");
                let packet;
                do {
                    const seconds = Math.round((Date.now() - started) / 1000);
                    notice.textContent = seconds < 2 ? `Загружаю ${target.label}…` : `Кузня готовит промпт ${target.label}… ${seconds} с`;
                    packet = await forge("packet", target);
                } while (packet.state === "preparing" && node.graph);
                if (!node.graph) return;
                await forge("loaded", { ...target, rev });
                replacePrompt(packet.text);
                message = `Загружен ${target.label}.` + (packet.stale ? " Внимание: промпт создан для прежних данных дубля." : "");
            } catch (error) {
                message = error.message;
            } finally {
                next.disabled = run.disabled = paste.disabled = false;
                next.style.opacity = run.style.opacity = paste.style.opacity = "";
            }
            notice.textContent = message;
        });
        address.addEventListener("click", async () => {
            const open = addressRow.style.display === "none";
            addressRow.style.display = open ? "flex" : "none";
            if (!open) return;
            try {
                addressField.value = (await (await api.fetchApi("/refpack_studio/forge_address")).json()).address;
            } catch (error) {
                notice.textContent = error.message;
            }
        });
        async function setAddress(path, body, progress) {
            find.disabled = save.disabled = true;
            notice.textContent = progress;
            try {
                addressField.value = (await post(path, body)).address;
                notice.textContent = `Адрес Кузни сохранён: ${addressField.value}`;
            } catch (error) {
                notice.textContent = error.message;
            } finally {
                find.disabled = save.disabled = false;
            }
        }
        find.addEventListener("click", () => setAddress("forge_find", {}, "Ищу Кузню в домашней сети…"));
        save.addEventListener("click", () => setAddress("forge_address", { address: addressField.value }, ""));
        for (const type of ["keydown", "paste"]) addressField.addEventListener(type, event => event.stopPropagation());
        run.addEventListener("click", async () => {
            // The Run command keeps the batch count; older or renamed commands fall back to one launch.
            const command = app.extensionManager?.command;
            if (command?.commands?.some?.(item => item.id === "Comfy.QueuePrompt")) await command.execute("Comfy.QueuePrompt");
            else await app.queuePrompt(0, 1);
        });
        paste.addEventListener("click", async () => {
            const attempt = ++readAttempt;
            let reason;
            if (!window.isSecureContext) {
                reason = "Для чтения в один клик откройте ComfyUI через HTTPS или localhost.";
            } else if (typeof navigator.clipboard?.readText !== "function") {
                reason = "Этот браузер не поддерживает чтение буфера кнопкой.";
            } else {
                let text;
                try {
                    text = await navigator.clipboard.readText();
                } catch (error) {
                    reason = !document.hasFocus() ? "Вкладка ComfyUI потеряла фокус."
                        : error.name === "NotAllowedError" ? "Браузер не разрешил чтение буфера кнопкой."
                        : "Браузеру не удалось прочитать буфер.";
                }
                if (attempt !== readAttempt) return;
                if (!reason) {
                    replacePrompt(text);
                    return;
                }
            }
            notice.textContent = reason + " Нажмите Ctrl+V или выберите «Вставить» в поле ниже.";
            pasteField.hidden = false;
            pasteField.focus();
        });
        refresh();
    },
});
