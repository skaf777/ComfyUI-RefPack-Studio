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

function speakersText(names) {
    const unique = [...new Set(names.filter(Boolean))];
    if (unique.length > 1) return `Говорят ${unique.length}: ${unique.join(", ")}.`;
    if (unique.length) return `Говорит: ${unique[0]}.`;
    return names.length ? "Говорящий не указан." : "Без реплик.";
}

function launchesText(comfy) {
    // Launches before this date were never recorded, so their absence proves nothing.
    if (!comfy) return "Записанных запусков нет (до 30.12.2026 они не записывались).";
    const time = new Date(comfy.last_at).toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    const result = { running: "в работе", ok: "готово", error: "ошибка", cancelled: "отменён" }[comfy.last_result] ?? "";
    return `Запусков записано: ${comfy.count}, последний ${time}, ${result}${comfy.last_computer ? `, ${comfy.last_computer}` : ""}.`;
}

function promptText(take) {
    if (take.prompt === "ready") return "Промпт готов.";
    if (take.prompt === "stale") return "Промпт есть, но данные дубля изменились.";
    return take.error ? `Промпт не создан: ${take.error}` : "Промпта ещё нет.";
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
        forge("launched", { ...take, prompt_id: promptId }).then(() => window.dispatchEvent(new Event("refpack-launch"))).catch(error =>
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
        next.style.fontWeight = "700";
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
        const who = document.createElement("div");
        who.style.cssText = "margin-top:6px;font-size:18px;line-height:1.3;font-weight:700";
        const state = document.createElement("div");
        state.style.cssText = "margin-top:2px;font-size:14px;font-weight:600";
        const upcoming = document.createElement("div");
        upcoming.style.cssText = "margin:5px 0;padding-top:5px;border-top:1px solid var(--border-color)";
        const info = document.createElement("div");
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
        pasteField.style.cssText = "width:100%;box-sizing:border-box;resize:none;margin:5px 0;padding:5px 8px;border:1px solid currentColor;border-radius:5px;background:var(--comfy-input-bg);color:inherit";
        // The node grows with this block, so an extra row never hides the buttons or the text.
        const content = document.createElement("div");
        panel.append(content);
        content.append(buttons, addressRow, notice, pasteField, who, speech, state, upcoming, info, cast);
        let panelHeight = 230;
        node.addDOMWidget("take_info", "refpack_info", panel, {
            serialize: false, getMinHeight: () => panelHeight, getMaxHeight: () => panelHeight,
        });
        const fit = () => node.setSize([Math.max(node.size[0], 470), Math.max(node.size[1], panelHeight + 218)]);
        fit();
        const heightObserver = new ResizeObserver(() => {
            const height = content.offsetHeight + 4;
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
            info.textContent = summary.info;
            cast.textContent = summary.cast ?? "";
            loaded = summary.heading ? { lines: dialoguePreview(text, summary.entries), heading: summary.heading } : null;
            known = null;
            render();
            notice.textContent = "";
            node.setDirtyCanvas(true, true);
            ask();
        }

        // What SceneForge knows about the loaded take and the one after it. Reading only.
        let loaded = null;
        let known = null;
        let asked = 0;
        function render() {
            const take = known?.take;
            speech.replaceChildren();
            who.textContent = state.textContent = "";
            if (loaded) {
                const spoken = loaded.lines.length ? loaded.lines : (take?.speakers ?? []).map(({ name, text }) => ({ speaker: name, quote: text }));
                who.textContent = `${take?.label ?? loaded.heading}. ${speakersText(spoken.map(line => line.speaker))}`;
                spoken.forEach((line, index) => {
                    const quote = line.quote || take?.speakers?.[index]?.text;
                    if (!quote) return;
                    const element = document.createElement("div");
                    element.textContent = `${spoken.length > 1 ? `${line.speaker || "Реплика"}: ` : ""}«${quote.length > 70 ? quote.slice(0, 70).trimEnd() + "…" : quote}»`;
                    element.title = quote;
                    speech.append(element);
                });
                state.textContent = !known ? "Спрашиваю Кузню…"
                    : known.error ? `Статус неизвестен. ${known.error}`
                    : !take ? "Этого дубля в Кузне нет."
                    : `Статус в Кузне: ${take.status_label}. ${launchesText(take.comfy)}${take.prompt === "stale" ? " Внимание: данные дубля изменились после создания промпта." : ""}`;
            }
            const following = known?.next;
            if (!loaded && (prompt.value ?? "").trim()) {
                who.textContent = "Свой текст, не дубль из Кузни";
                state.textContent = "Можно запускать. Ни на какой дубль в Кузне запуск не запишется.";
            } else if (!loaded) {
                who.textContent = "Дубль ещё не загружен";
                if (following) state.textContent = "Нажмите «Следующий дубль»: нода сама возьмёт его из Кузни, буфер не нужен.";
                else if (known?.error) state.textContent = known.error;
            }
            upcoming.textContent = !known || known.error ? ""
                : following ? `Следующий: ${following.label}. ${speakersText(following.speakers.map(line => line.name))} ${following.status_label}. ${promptText(following)}`
                : known.marked ? "Следующий: дубли до конца списка уже взяты." : "В Кузне нажмите «Начать отсюда» в строке нужного дубля, затем здесь «Следующий дубль». Буфер не нужен.";
            upcoming.hidden = !upcoming.textContent;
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
        const askSoon = () => setTimeout(ask, 700);
        api.addEventListener?.("execution_success", askSoon);
        window.addEventListener("focus", ask);
        window.addEventListener("refpack-launch", askSoon);
        const removed = node.onRemoved;
        node.onRemoved = function (...args) {
            clearInterval(timer);
            heightObserver.disconnect();
            api.removeEventListener?.("execution_success", askSoon);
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
            ask();
        });
        address.addEventListener("click", async () => {
            const open = addressRow.style.display === "none";
            addressRow.style.display = open ? "flex" : "none";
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
                if (!error) addressRow.style.display = "none";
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
            addressRow.style.display = "none";
            pasteField.hidden = false;
            pasteField.focus();
        });
        refresh();
    },
});
