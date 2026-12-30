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
    let last;
    for (let i = 0; i < lines.length; i++) {
        const who = lines[i].match(/^SPEAKER\s*:\s*(.*)$/i);
        if (who) {
            const label = who[1].replace(/\.$/, "").trim();
            const picture = label.match(/^<Picture \d+>/i)?.[0];
            const named = picture && label.slice(picture.length).replace(/^[\s—–:-]+/, "");
            const character = picture && Array.isArray(entries) && entries.find(c => c?.picture === picture && c.subject_type !== "OBJECT");
            speaker = named || character?.name || label;
            // The speaker can also follow its DIALOGUE line.
            if (last && !last.speaker) last.speaker = speaker;
            continue;
        }
        const dialogue = lines[i].match(/^DIALOGUE(?:\s*\|.*?)?\s*:(?=\s|["«“]|$)\s*(.*)$/i);
        if (!dialogue) continue;
        // The line itself may follow the timing, with or without quotes, and may repeat its speaker.
        const following = lines[i + 1] ?? "";
        const content = (dialogue[1] || (/^(?:ADDRESSEE|SPEAKER)\b/i.test(following) ? "" : following))
            .replace(/^<Picture \d+>[^:"«“]*:\s*/i, "");
        if (/^(?:none|no dialogue|нет реплик)[.!]?$/i.test(content)) continue;
        const quote = /^<Picture/i.test(content) ? "" : content.replace(/^["«“]|["»”]$/g, "").trim();
        last = { speaker, quote };
        previews.push(last);
    }
    return previews;
}

const styles = `
.rpp{box-sizing:border-box;overflow:auto;color:#e8edf4;font:13px/1.4 system-ui,sans-serif;overflow-wrap:anywhere}
.rpp [hidden],.rpp div:empty{display:none!important}
.rpp button{cursor:pointer;font:inherit;border-radius:6px;border:1px solid #3a4759;background:#1a2028;color:#e8edf4;padding:4px 10px}
.rpp button:hover{filter:brightness(1.2)}
.rpp button:disabled{opacity:.45;cursor:default}
.rpp .rpp-main{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.rpp .rpp-main button{font-size:15px;font-weight:700;padding:9px 6px}
.rpp .rpp-next{background:#2f6fed;border-color:#2f6fed;color:#fff}
.rpp .rpp-run{border:1px solid #4a86ff;color:#a9c5ff}
.rpp .rpp-tools{display:flex;gap:6px;margin-top:6px}
.rpp .rpp-tools button{font-size:12px;padding:2px 8px;background:#0d1015aa;border-color:transparent;color:#b6c0ce}
.rpp .rpp-row{display:flex;gap:6px;margin-top:6px}
.rpp input,.rpp textarea{box-sizing:border-box;flex:1;min-width:0;width:100%;padding:5px 8px;border:1px solid #3a4759;border-radius:6px;background:#0d1015;color:#e8edf4;font:inherit;resize:none}
.rpp textarea{margin-top:6px;border-color:#4a86ff}
.rpp .rpp-notice{margin-top:6px;padding:6px 10px;border-radius:6px;background:#182338;color:#c9dbff}
.rpp .rpp-card{margin-top:8px;padding:10px 12px;border-radius:8px;background:#111419;border-left:6px solid #6b7280}
.rpp .rpp-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.rpp .rpp-row-number{font-size:28px;line-height:1.1;font-weight:800}
.rpp .rpp-badge{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:99px;background:#48515f;color:#fff;font-size:14px;font-weight:800;white-space:nowrap}
.rpp .rpp-label{margin-top:8px;color:#8b96a7;font-size:11px;font-weight:700;letter-spacing:.08em}
.rpp .rpp-name{color:#ffd166;font-size:24px;line-height:1.2;font-weight:800}
.rpp .rpp-name.rpp-silent{color:#8b96a7;font-size:18px}
.rpp .rpp-quote{color:#b6c0ce;font-style:italic}
.rpp .rpp-chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.rpp .rpp-chip{padding:2px 8px;border-radius:5px;background:#202832;color:#c5cedb;font-size:12px}
.rpp .rpp-warn{background:#3d2f12;color:#f2b34b}
.rpp .rpp-dim{margin-top:8px;color:#76839a;font-size:11px}
.rpp .rpp-done{border-left-color:#ef4444}.rpp .rpp-done .rpp-badge{background:#dc2626}
.rpp .rpp-busy{border-left-color:#f2b34b}.rpp .rpp-busy .rpp-badge{background:#f2b34b;color:#2b1d00}
.rpp .rpp-todo{border-left-color:#22c55e}.rpp .rpp-todo .rpp-badge{background:#22c55e;color:#04210f}
.rpp .rpp-upcoming{padding:7px 12px;background:#111419b3;color:#b6c0ce}
.rpp .rpp-upcoming .rpp-label{margin:0}
.rpp .rpp-upcoming .rpp-row-number{font-size:16px}
.rpp .rpp-upcoming .rpp-name{flex:1;font-size:15px;color:#d9bd7c}
.rpp .rpp-upcoming .rpp-badge{font-size:11px;padding:1px 8px}
.rpp .rpp-upcoming .rpp-dim{margin-top:2px;font-size:12px;color:#a3adbc}
`;

function box(className, text = "", ...children) {
    const element = document.createElement("div");
    element.className = className;
    element.textContent = text;
    element.append(...children);
    return element;
}

// A render that never reported its end (a crash, a restart) stops looking active after this time.
const RUNNING_MS = 3 * 60 * 60 * 1000;
const isRunning = comfy => comfy?.last_result === "running" && Date.now() - new Date(comfy.last_at) < RUNNING_MS;

// Red: marked as rendered in SceneForge, or a recorded launch finished. The mark itself is never changed.
function statusOf(take) {
    if (!take) return { card: "", badge: "" };
    const { comfy } = take;
    if (isRunning(comfy)) return { card: "rpp-busy", badge: "▶ РЕНДЕРИТСЯ" };
    return take.status === "rendered" || comfy?.done > 0 || comfy?.last_result === "ok"
        ? { card: "rpp-done", badge: "✓ ОТРЕНДЕРЕН" }
        : { card: "rpp-todo", badge: "○ НЕ ОТРЕНДЕРЕН" };
}

function launchChip(comfy) {
    if (!comfy) {
        const chip = box("rpp-chip", "Запусков не записано");
        chip.title = "Запуски до 30.12.2026 не записывались, поэтому дубль мог рендериться раньше.";
        return chip;
    }
    const time = new Date(comfy.last_at).toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    const result = { running: isRunning(comfy) ? "в работе" : "чем закончился, неизвестно", ok: "готово", error: "ошибка", cancelled: "отменён" }[comfy.last_result];
    return box("rpp-chip", [`Запусков: ${comfy.count}`, time, result, comfy.last_computer].filter(Boolean).join(" · "));
}

function promptText(take) {
    if (take.prompt === "ready") return "✓ Промпт готов";
    if (take.prompt === "stale") return "Промпт есть, но данные дубля изменились";
    return take.error ? `Промпт не создан: ${take.error}` : "Промпта ещё нет, Кузня создаст его по кнопке";
}

const namesOf = names => [...new Set(names.filter(Boolean))].join(", ") || (names.length ? "Говорящий не указан" : "Без реплик");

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
        forge("launched", { ...take, prompt_id: promptId }).then(() => window.dispatchEvent(new Event("refpack-launch"))).catch(error =>
            app.extensionManager?.toast?.add?.({ severity: "warn", summary: "Кузня не записала запуск", detail: error.message, life: 6000 }));
    }
}

app.registerExtension({
    name: "RefPackStudio.Prompt",
    setup() {
        const sheet = document.createElement("style");
        sheet.textContent = styles;
        document.head.append(sheet);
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
        panel.className = "rpp";
        function button(label) {
            const element = document.createElement("button");
            element.type = "button";
            element.textContent = label;
            return element;
        }
        const next = button("Следующий дубль");
        next.className = "rpp-next";
        const run = button("Генерация");
        run.className = "rpp-run";
        const paste = button("Загрузить из буфера");
        const address = button("Адрес Кузни");
        const buttons = box("rpp-main", "", next, run);
        const tools = box("rpp-tools", "", paste, address);
        const addressRow = document.createElement("div");
        addressRow.className = "rpp-row";
        addressRow.hidden = true;
        const addressField = document.createElement("input");
        addressField.type = "text";
        addressField.placeholder = "192.168.1.10";
        addressField.setAttribute("aria-label", "Адрес Кузни");
        const find = button("Найти");
        const save = button("Сохранить");
        addressRow.append(addressField, find, save);
        const current = box("");
        const upcoming = box("");
        const notice = document.createElement("div");
        notice.className = "rpp-notice";
        notice.setAttribute("role", "status");
        const pasteField = document.createElement("textarea");
        pasteField.hidden = true;
        pasteField.rows = 1;
        pasteField.placeholder = "Вставьте текст рефпака";
        pasteField.setAttribute("aria-label", pasteField.placeholder);
        // The node grows with this block, so an extra row never hides the buttons or the text.
        const content = document.createElement("div");
        panel.append(content);
        content.append(buttons, tools, addressRow, notice, pasteField, current, upcoming);
        let panelHeight = 230;
        const widget = node.addDOMWidget("take_info", "refpack_info", panel, {
            serialize: false, getMinHeight: () => panelHeight, getMaxHeight: () => panelHeight,
        });
        const fit = () => node.setSize([Math.max(node.size[0], 470), Math.max(node.size[1], panelHeight + 218)]);
        fit();
        const heightObserver = new ResizeObserver(() => {
            // ComfyUI draws the panel smaller than the widget by its margin on each side.
            const height = content.offsetHeight + 2 * (widget?.margin ?? 10) + 2;
            if (!content.offsetHeight || height === panelHeight) return;
            panelHeight = height;
            fit();
            node.setDirtyCanvas(true, true);
        });
        heightObserver.observe(content);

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
            loaded = summary.heading ? { ...summary, lines: dialoguePreview(text, summary.entries) } : null;
            problem = text.trim() ? summary.info : "";
            known = null;
            render();
            notice.textContent = "";
            node.setDirtyCanvas(true, true);
            ask();
        }

        // What SceneForge knows about the loaded take and the one after it. Reading only.
        let loaded = null;
        let problem = "";
        let known = null;
        let asked = 0;
        function render() {
            const take = known?.take;
            const following = known?.next;
            if (loaded) {
                const status = statusOf(take);
                const spoken = loaded.lines.length ? loaded.lines : (take?.speakers ?? []).map(({ name, text }) => ({ speaker: name, quote: text }));
                const voices = new Map();
                spoken.forEach((line, index) => {
                    const name = line.speaker || "Говорящий не указан";
                    voices.set(name, [...voices.get(name) ?? [], line.quote || take?.speakers?.[index]?.text || ""]);
                });
                const speech = [...voices].flatMap(([name, quotes]) => {
                    const full = quotes.filter(Boolean).join(" … ");
                    const quote = box("rpp-quote", full && `«${full.length > 70 ? full.slice(0, 70).trimEnd() + "…" : full}»`);
                    quote.title = full;
                    return [box("rpp-name", name), quote];
                });
                if (!speech.length) speech.push(box("rpp-name rpp-silent", "Без реплик"));
                const badge = box("rpp-badge", !known ? "Спрашиваю Кузню…" : known.error ? "? СТАТУС НЕИЗВЕСТЕН" : take ? status.badge : "НЕТ В КУЗНЕ");
                if (take) badge.title = `Статус в Кузне: ${take.status_label}`;
                const chips = box("rpp-chips");
                if (take) chips.append(box("rpp-chip", `В Кузне: ${take.status_label}`), launchChip(take.comfy));
                if (take?.prompt === "stale") chips.append(box("rpp-chip rpp-warn", "Данные дубля изменились после создания промпта"));
                if (known?.error) chips.append(box("rpp-chip rpp-warn", known.error));
                current.className = `rpp-card ${status.card}`;
                current.replaceChildren(
                    box("rpp-head", "", box("rpp-row-number", take?.label ?? loaded.heading), badge),
                    box("rpp-label", voices.size > 1 ? `ГОВОРЯТ ${voices.size}` : voices.size ? "ГОВОРИТ" : ""), ...speech, chips,
                    box("rpp-dim", `${loaded.info} · ${loaded.cast}`));
            } else {
                const custom = Boolean(problem);
                current.className = "rpp-card";
                current.replaceChildren(
                    box("rpp-name rpp-silent", custom ? "Свой текст, не дубль из Кузни" : "Дубль ещё не загружен"),
                    box("rpp-quote", custom ? "Можно запускать. Ни на какой дубль в Кузне запуск не запишется."
                        : following ? "Нажмите «Следующий дубль», нода сама возьмёт его из Кузни." : known?.error ?? ""),
                    box("rpp-dim", problem));
            }
            upcoming.className = `rpp-card rpp-upcoming ${statusOf(following).card}`;
            upcoming.replaceChildren();
            upcoming.hidden = !known || Boolean(known.error);
            if (following) {
                upcoming.append(
                    box("rpp-label", "СЛЕДУЮЩИЙ"),
                    box("rpp-head", "", box("rpp-row-number", following.label), box("rpp-name", namesOf(following.speakers.map(line => line.name))), box("rpp-badge", statusOf(following).badge)),
                    box("rpp-dim", promptText(following)));
            } else {
                upcoming.append(known?.marked ? "Дубли до конца списка уже взяты." : "В Кузне нажмите «Начать отсюда» в строке нужного дубля, затем здесь «Следующий дубль».");
            }
        }
        async function ask() {
            const attempt = ++asked;
            let answer;
            try {
                answer = await forge("info", takeOf(prompt.value ?? "") ?? {});
            } catch (error) {
                answer = { error: error.message };
            }
            if (attempt !== asked) return answer;
            known = answer;
            render();
            return answer;
        }
        const timer = setInterval(() => { if (!document.hidden && node.graph) ask(); }, 10000);
        // The server reports the result of a render within a few seconds of its end.
        const askSoon = () => [700, 3500].forEach(delay => setTimeout(ask, delay));
        const endings = ["execution_success", "execution_error", "execution_interrupted"];
        for (const type of endings) api.addEventListener?.(type, askSoon);
        window.addEventListener("focus", ask);
        window.addEventListener("refpack-launch", askSoon);
        const removed = node.onRemoved;
        node.onRemoved = function (...args) {
            clearInterval(timer);
            heightObserver.disconnect();
            for (const type of endings) api.removeEventListener?.(type, askSoon);
            window.removeEventListener("focus", ask);
            window.removeEventListener("refpack-launch", askSoon);
            return removed?.apply(this, args);
        };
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
            fit();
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
                message = "";
            } catch (error) {
                message = error.message;
            } finally {
                next.disabled = run.disabled = paste.disabled = false;
                }
            notice.textContent = message;
            ask();
        });
        address.addEventListener("click", async () => {
            const open = addressRow.hidden;
            addressRow.hidden = !open;
            if (open) pasteField.hidden = true;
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
                const { error } = await ask() ?? {};
                notice.textContent = error ? `Адрес сохранён, но связи нет. ${error}` : `Кузня отвечает. Адрес сохранён: ${addressField.value}`;
                if (!error) addressRow.hidden = true;
            } catch (error) {
                notice.textContent = error.message;
            } finally {
                find.disabled = save.disabled = false;
            }
        }
        find.addEventListener("click", () => setAddress("forge_find", {}, "Ищу Кузню в домашней сети…"));
        save.addEventListener("click", () => setAddress("forge_address", { address: addressField.value }, "Проверяю связь с Кузней…"));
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
                reason = `Браузер не даёт кнопке читать буфер на адресе ${location.origin}. Один раз откройте chrome://flags/#unsafely-treat-insecure-origin-as-secure, впишите этот адрес, выберите Enabled и перезапустите браузер.`;
            } else if (typeof navigator.clipboard?.readText !== "function") {
                reason = "Этот браузер не поддерживает чтение буфера кнопкой.";
            } else {
                let text;
                try {
                    text = await navigator.clipboard.readText();
                } catch (error) {
                    reason = !document.hasFocus() ? "Вкладка ComfyUI потеряла фокус."
                        : error.name === "NotAllowedError" ? `Браузер запретил ${location.origin} читать буфер. Один раз нажмите на значок слева от адреса страницы, откройте настройки сайта, «Буфер обмена», выберите «Разрешить» и обновите страницу.`
                        : "Браузеру не удалось прочитать буфер.";
                }
                if (attempt !== readAttempt) return;
                if (!reason) {
                    replacePrompt(text);
                    return;
                }
            }
            notice.textContent = reason + " После этого хватит одного клика. Сейчас нажмите Ctrl+V в поле ниже.";
            addressRow.hidden = true;
            pasteField.hidden = false;
            pasteField.focus();
        });
        refresh();
    },
});
