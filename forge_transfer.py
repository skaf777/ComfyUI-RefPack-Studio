"""Bridge between RefPack Prompt and SceneForge on this computer or in the home network.

The browser cannot call SceneForge from the ComfyUI page, so these routes forward a fixed set of
actions. Nothing here queues a render.
"""

import asyncio
import ipaddress
import json
import logging
import os
import socket
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

DEFAULT_URL = "http://127.0.0.1:8765"
NETWORK_PORT = 8766
ADDRESS_FILE = Path(__file__).resolve().parent / "forge_address.txt"
ACTIONS = ("next", "packet", "loaded", "launched", "info")
POLL_SECONDS = 2
REPORT_ATTEMPTS = 60
REPORT_RETRY_SECONDS = 10

_trackers = set()


def parse_address(text):
    """Base URL of SceneForge from what a person types: an IP, host:port or a whole URL."""
    text = str(text or "").strip()
    parts = urlsplit(text if "://" in text else f"http://{text}")
    host = parts.hostname
    if parts.scheme != "http" or not host or any(c.isspace() for c in host):
        raise ValueError("Не похоже на адрес. Нужен вид 192.168.1.10")
    local = host in ("localhost", "127.0.0.1")
    return f"http://{host}:{parts.port or (8765 if local else NETWORK_PORT)}"


def forge_url():
    """The address saved in the node, then SCENEFORGE_URL, then SceneForge on this computer."""
    try:
        return parse_address(ADDRESS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return os.environ.get("SCENEFORGE_URL", DEFAULT_URL).rstrip("/")


def save_address(text):
    if str(text or "").strip():
        ADDRESS_FILE.write_text(parse_address(text), encoding="utf-8")
    else:
        ADDRESS_FILE.unlink(missing_ok=True)
    return forge_url()


def own_addresses():
    found = set()
    try:
        found.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.168.255.255", 9))  # UDP: picks the interface, sends nothing
            found.add(probe.getsockname()[0])
        except OSError:
            pass
    return sorted(a for a in found if ipaddress.ip_address(a).is_private and not ipaddress.ip_address(a).is_loopback)


async def find_forge():
    """First SceneForge that answers: this computer, then its own /24 on the transfer port."""
    limit = asyncio.Semaphore(64)

    async def answers(session, url, path):
        async with limit:
            try:
                async with session.get(url + path) as response:
                    data = json.loads(await response.text())
                    return url if response.status == 200 and data.get("app") == "SceneForge" else None
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError):
                return None

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1.5)) as session:
        if url := await answers(session, DEFAULT_URL, "/api/health"):
            return url
        prefixes = sorted({address.rsplit(".", 1)[0] for address in own_addresses()})[:4]
        found = await asyncio.gather(*(
            answers(session, f"http://{prefix}.{n}:{NETWORK_PORT}", "/api/comfy-transfer/hello")
            for prefix in prefixes for n in range(1, 255)))
    return next((url for url in found if url), None)


async def call_forge(action, body):
    """(HTTP status, JSON answer) of one SceneForge transfer action."""
    url = forge_url()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
            async with session.post(f"{url}/api/comfy-transfer/{action}", json=body) as response:
                data = json.loads(await response.text())
                if response.status == 404 and data.get("error") in ("API-метод не найден", "Действие не найдено."):
                    data = {"error": "Кузня работает на старой версии. Перезапустите её."}
                return response.status, data
    except asyncio.TimeoutError:
        return 504, {"error": "Кузня не ответила вовремя. Попробуйте ещё раз."}
    except (aiohttp.ClientError, ValueError):
        if urlsplit(url).hostname in ("localhost", "127.0.0.1"):
            return 502, {"error": "Кузня не отвечает. Проверьте, что она запущена. Если она на другом компьютере, нажмите «Адрес Кузни»."}
        return 502, {"error": f"Кузня {url} не отвечает. Проверьте, что она запущена и что этому компьютеру включён доступ в её настройках."}


def prompt_result(queue, prompt_id):
    """'ok', 'error' or 'cancelled' for a finished prompt, 'waiting' in the queue, None when unknown."""
    entry = queue.get_history(prompt_id=prompt_id).get(prompt_id)
    if entry is not None:
        status = entry.get("status") or {}
        if any(message[0] == "execution_interrupted" for message in status.get("messages") or []):
            return "cancelled"
        return "error" if status.get("status_str") == "error" else "ok"
    running, pending = queue.get_current_queue()
    return "waiting" if any(item[1] == prompt_id for item in [*running, *pending]) else None


async def track(queue, body):
    """Report the outcome of a queued take, also when the browser tab is already closed."""
    missing = 0
    while True:
        result = prompt_result(queue, body["prompt_id"])
        # The prompt can move from the queue to the history between the two reads.
        missing = missing + 1 if result is None else 0
        if missing > 1:
            result = "cancelled"
        if result in ("ok", "error", "cancelled"):
            for _ in range(REPORT_ATTEMPTS):
                status, data = await call_forge("finished", {**body, "result": result})
                if status not in (502, 504):
                    break
                await asyncio.sleep(REPORT_RETRY_SECONDS)  # SceneForge may be restarting
            if status != 200:
                logging.warning("RefPack Prompt: SceneForge did not record the result: %s", data.get("error"))
            return
        await asyncio.sleep(POLL_SECONDS)


def register(server):
    @server.routes.get("/refpack_studio/forge_address")
    async def get_address(request):
        return web.json_response({"address": forge_url()})

    @server.routes.post("/refpack_studio/forge_address")
    async def set_address(request):
        try:
            return web.json_response({"address": save_address((await request.json()).get("address"))})
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=400)

    @server.routes.post("/refpack_studio/forge_find")
    async def find(request):
        url = await find_forge()
        if url:
            return web.json_response({"address": save_address(url)})
        own = " или ".join(own_addresses()) or "не определён"
        return web.json_response({"error": f"Кузня не найдена. Проверьте, что она запущена и что в её настройках (КОМПЬЮТЕРЫ) включён доступ для этого компьютера: {own}."}, status=404)

    @server.routes.post("/refpack_studio/forge/{action}")
    async def forge_action(request):
        action = request.match_info["action"]
        if action not in ACTIONS:
            return web.json_response({"error": "Неизвестное действие."}, status=404)
        body = await request.json()
        status, data = await call_forge(action, body)
        if action == "launched" and status == 200 and body.get("prompt_id"):
            task = asyncio.create_task(track(server.prompt_queue, body))
            _trackers.add(task)
            task.add_done_callback(_trackers.discard)
        return web.json_response(data, status=status)
