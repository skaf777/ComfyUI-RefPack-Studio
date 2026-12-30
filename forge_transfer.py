"""Bridge between RefPack Prompt and the local SceneForge server.

The browser cannot call SceneForge from the ComfyUI page, so these routes forward a fixed set of
actions. Nothing here queues a render.
"""

import asyncio
import json
import logging
import os

import aiohttp
from aiohttp import web

FORGE_URL = os.environ.get("SCENEFORGE_URL", "http://127.0.0.1:8765").rstrip("/")
ACTIONS = ("next", "packet", "loaded", "launched")
POLL_SECONDS = 2

_trackers = set()


async def call_forge(action, body):
    """(HTTP status, JSON answer) of one SceneForge transfer action."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
            async with session.post(f"{FORGE_URL}/api/comfy-transfer/{action}", json=body) as response:
                data = json.loads(await response.text())
                if response.status == 404 and data.get("error") == "API-метод не найден":
                    data = {"error": "Кузня работает на старой версии. Перезапустите её."}
                return response.status, data
    except asyncio.TimeoutError:
        return 504, {"error": "Кузня не ответила вовремя. Попробуйте ещё раз."}
    except (aiohttp.ClientError, ValueError):
        return 502, {"error": "Кузня не отвечает. Проверьте, что она запущена."}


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
            status, data = await call_forge("finished", {**body, "result": result})
            if status != 200:
                logging.warning("RefPack Prompt: SceneForge did not record the result: %s", data.get("error"))
            return
        await asyncio.sleep(POLL_SECONDS)


def register(server):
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
