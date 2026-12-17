"""The FastAPI application behind the phone app. API reference: docs/APP.md.

Every route except ``/api/health`` needs the access token, as ``Authorization: Bearer
<token>`` or, where a browser can't set headers (``<img>`` sources, WebSocket), as a
``?token=`` query parameter.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

from rcfc import __version__
from rcfc.app.auth import token_matches
from rcfc.app.runtime import BusyError, Runtime
from rcfc.log import get_logger

log = get_logger(__name__)

STATUS_PUSH_S = 0.2  # WebSocket status updates: 5 per second
MJPEG_BOUNDARY = b"rcfcframe"


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return request.query_params.get("token")


def default_web_dir() -> Path:
    """``web/dist`` in the repository (built with ``npm run build`` in ``web/``)."""
    return Path(__file__).resolve().parents[3] / "web" / "dist"


NOT_BUILT = """<!doctype html><meta name="viewport" content="width=device-width">
<title>RCFC</title><body style="font-family:sans-serif;padding:2em;background:#111;color:#eee">
<h1>RCFC server is running</h1><p>The phone app is not built yet. On the laptop:</p>
<pre>cd web
npm install
npm run build</pre><p>then restart <code>rcfc serve</code> and reload this page.</p>"""


def create_app(
    runtime: Runtime,
    token: str,
    *,
    manage_runtime: bool = True,
    web_dir: Path | None = None,
) -> FastAPI:
    """Build the app. With ``manage_runtime`` the app starts and closes the runtime.

    ``web_dir``: the built phone app (static files), served at ``/``. The page itself
    holds no secrets, so it loads without the token; it then asks for one."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if manage_runtime:
            runtime.start()
        try:
            yield
        finally:
            if manage_runtime:
                runtime.close()

    app = FastAPI(title="RCFC", version=__version__, lifespan=lifespan)
    app.state.runtime = runtime

    def require_token(request: Request) -> None:
        if not token_matches(token, _bearer(request)):
            raise HTTPException(status_code=401, detail="missing or wrong token")

    auth = [Depends(require_token)]

    # -- health and status -----------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/status", dependencies=auth)
    def status() -> dict[str, Any]:
        return runtime.status()

    @app.get("/api/events", dependencies=auth)
    def events(kind: str | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 50):
        return runtime.store.list_events(kind, limit)

    # -- commands --------------------------------------------------------------------------

    @app.post("/api/stop", dependencies=auth)
    def stop() -> dict[str, Any]:
        return runtime.stop(source="app-http")

    @app.post("/api/clear-fault", dependencies=auth)
    def clear_fault() -> dict[str, Any]:
        runtime.clear_fault()
        return runtime.status()

    @app.post("/api/ready-pose", dependencies=auth)
    def ready_pose() -> dict[str, Any]:
        try:
            job = runtime.start_ready_pose()
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return job.to_json()

    @app.post("/api/find", dependencies=auth)
    def find() -> dict[str, Any]:
        """Job: Find My Cat (search, aim, photo). Progress arrives as ``job`` events."""
        if runtime.finder is None:
            raise HTTPException(status_code=503, detail="Find My Cat is not available")
        try:
            job = runtime.finder.start()
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return job.to_json()

    # -- live view -------------------------------------------------------------------------

    @app.get("/stream.mjpg", dependencies=auth)
    async def stream(
        frames: Annotated[int | None, Query(ge=1)] = None,
        fps: Annotated[float | None, Query(gt=0, le=30)] = None,
    ) -> StreamingResponse:
        """MJPEG live view (``<img src="/stream.mjpg?token=...">`` works in Safari and
        Chrome). ``frames`` ends the stream after that many frames (for tests)."""
        period = 1.0 / (fps or runtime.camera.fps)

        async def body() -> AsyncIterator[bytes]:
            last = -1
            sent = 0
            while frames is None or sent < frames:
                frame = runtime.camera.latest()
                if frame is None or frame.index == last:
                    await asyncio.sleep(0.02)
                    continue
                last = frame.index
                data = await asyncio.to_thread(runtime.live_jpeg, frame)
                yield (
                    b"--" + MJPEG_BOUNDARY + b"\r\nContent-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                )
                sent += 1
                await asyncio.sleep(period)

        return StreamingResponse(
            body(),
            media_type="multipart/x-mixed-replace; boundary=" + MJPEG_BOUNDARY.decode(),
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    # -- photos ----------------------------------------------------------------------------

    @app.post("/api/capture", dependencies=auth)
    def capture() -> dict[str, Any]:
        try:
            photo = runtime.capture("manual")
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return photo.to_json()

    @app.get("/api/photos", dependencies=auth)
    def photos(
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        return [p.to_json() for p in runtime.store.list_photos(limit, before_id)]

    @app.get("/api/photos/{photo_id}", dependencies=auth)
    def photo(photo_id: int) -> dict[str, Any]:
        p = runtime.store.get_photo(photo_id)
        if p is None:
            raise HTTPException(status_code=404, detail="no such photo")
        return p.to_json()

    @app.get("/api/photos/{photo_id}/image", dependencies=auth)
    def photo_image(photo_id: int) -> FileResponse:
        p = runtime.store.get_photo(photo_id)
        if p is None or not runtime.store.photo_path(p).is_file():
            raise HTTPException(status_code=404, detail="no such photo")
        return FileResponse(
            runtime.store.photo_path(p),
            media_type="image/jpeg",
            filename=p.filename,
            content_disposition_type="inline",
            headers={"Cache-Control": "private, max-age=31536000, immutable"},
        )

    @app.delete("/api/photos/{photo_id}", dependencies=auth)
    def delete_photo(photo_id: int) -> dict[str, Any]:
        if not runtime.store.delete_photo(photo_id):
            raise HTTPException(status_code=404, detail="no such photo")
        runtime.events.publish({"type": "photo_deleted", "id": photo_id})
        return {"deleted": photo_id}

    @app.get("/api/frame.jpg", dependencies=auth)
    async def frame_jpg():  # type: ignore[no-untyped-def]
        """The newest camera frame (for clients that can't show MJPEG)."""
        from fastapi.responses import Response

        frame = runtime.camera.latest()
        if frame is None:
            raise HTTPException(status_code=503, detail="no camera frame yet")
        data = await asyncio.to_thread(runtime.camera.jpeg, frame)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # -- WebSocket ---------------------------------------------------------------------------

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        """Server -> phone: ``status`` every 0.2 s and events (``stop``, ``stopped``,
        ``job``, ``photo``, ``fault``, ...). Phone -> server: ``{"type": "stop"}`` (the
        fastest way to stop) and ``{"type": "ping"}``."""
        if not token_matches(token, socket.query_params.get("token")):
            await socket.close(code=4401)
            return
        await socket.accept()
        queue = runtime.events.subscribe()
        send_lock = asyncio.Lock()

        async def send(message: dict[str, Any]) -> None:
            async with send_lock:
                await socket.send_json(message)

        async def sender() -> None:
            while True:
                await send({"type": "status", "status": runtime.status()})
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(STATUS_PUSH_S):
                        while True:
                            await send(await queue.get())

        async def receiver() -> None:
            while True:
                msg = await socket.receive_json()
                kind = msg.get("type") if isinstance(msg, dict) else None
                if kind == "stop":
                    await asyncio.to_thread(runtime.stop, "app-ws")
                elif kind == "ping":
                    await send({"type": "pong", "id": msg.get("id")})

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            for t in tasks:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await t
            runtime.events.unsubscribe(queue)
            with contextlib.suppress(Exception):
                await socket.close()

    @app.exception_handler(BusyError)
    async def busy(_request: Request, exc: BusyError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    # -- the phone app (static files); registered last so the API routes win --------------

    if web_dir is not None and (web_dir / "index.html").is_file():
        app.mount("/", NoCacheIndex(directory=web_dir, html=True), name="web")
    else:

        @app.get("/", response_class=HTMLResponse)
        def not_built() -> str:
            return NOT_BUILT

    return app


class NoCacheIndex(StaticFiles):
    """Static files; ``index.html`` and the manifest are never cached, so a rebuilt app
    shows up on the phone at the next reload (the hashed assets can be cached)."""

    async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]
        response = await super().get_response(path, scope)
        if path in ("", ".", "index.html", "manifest.webmanifest"):
            response.headers["Cache-Control"] = "no-cache"
        return response
