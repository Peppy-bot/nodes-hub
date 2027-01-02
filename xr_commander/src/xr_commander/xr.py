"""The headset session: everything that knows teleop_xr exists.

Owns the server lifecycle only; what an XR frame is lives in `devices`, so the
clutch and publishers never import a web stack. teleop_xr serves the page at
'/' itself; the routes behind the page's Robot card are `robot_choice`'s,
and the task page beside it is `task_page`'s.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import socket
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import teleop_xr
import uvicorn
from fastapi import APIRouter, FastAPI
from teleop_xr.config import TeleopSettings, ViewConfig
from teleop_xr.video_stream import VideoSource
from uvicorn.protocols.http.auto import AutoHTTPProtocol

from xr_commander.bus import MACHINE_CLOCK, log
from xr_commander.devices import XrFrame, head_tracked, parse_hands
from xr_commander.open_pages import OpenPages

_SERVER_START_TIMEOUT_S = 5.0
_SERVER_STOP_TIMEOUT_S = 2.0
# A page's connection is probed after this silence, and ended when nothing
# answers for `_PEER_TIMEOUT_S`.
_PEER_PROBE_IDLE_S = 10
_PEER_PROBE_PERIOD_S = 5
_PEER_TIMEOUT_S = 25


def include_router_first(app: FastAPI, router: APIRouter) -> None:
    """Add `router` ahead of every route the app already has.

    teleop_xr mounts its frontend at '/', which matches every path, so routes
    appended after it are unreachable.
    """
    appended_from = len(app.router.routes)
    app.include_router(router)
    appended = app.router.routes[appended_from:]
    del app.router.routes[appended_from:]
    app.router.routes[:0] = appended


class _PageConnection(AutoHTTPProtocol):
    """A browser's connection, ended when its machine falls silent. A headset
    that is switched off, sleeps or leaves the network closes nothing, and its
    page would stay open here for as long as the node runs."""

    def connection_made(self, transport) -> None:
        connection = transport.get_extra_info("socket")
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for option, value in (
            (socket.TCP_KEEPIDLE, _PEER_PROBE_IDLE_S),
            (socket.TCP_KEEPINTVL, _PEER_PROBE_PERIOD_S),
            (socket.TCP_USER_TIMEOUT, _PEER_TIMEOUT_S * 1000),
        ):
            connection.setsockopt(socket.IPPROTO_TCP, option, value)
        super().connection_made(transport)


def _log_failure(shown: concurrent.futures.Future) -> None:
    if not shown.cancelled() and shown.exception() is not None:
        log(f"failed to send the camera panels to the pages: {shown.exception()!r}")


def wait_until_started(
    started: Callable[[], bool],
    alive: Callable[[], bool],
    timeout_s: float,
    tick_s: float = 0.05,
) -> bool:
    """Poll `started()` until true, the thread dies, or the timeout passes."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if started():
            return True
        if not alive():
            return False
        time.sleep(tick_s)
    return False


class XrSession:
    """Owns the teleop_xr server and the latest frame it produced.

    The server runs its own loop on a thread; the lock covers the frame
    hand-off, and the frames themselves are immutable. The views are the
    headset's panels, one per named video source: the session's own, floating
    above the row of the ones `show_views` names, on every page.
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        tls_cert_path: Path,
        tls_key_path: Path,
        video_sources: dict[str, VideoSource],
    ) -> None:
        self._lock = threading.Lock()
        self._latest: XrFrame | None = None
        self._thread: threading.Thread | None = None
        self._own_sources = dict(video_sources)

        self._settings = TeleopSettings(
            host=host,
            port=port,
            input_mode="controller",
            # A tracked controller reports its true attitude; zero the
            # phone-tilt offset.
            natural_phone_orientation_euler=[0.0, 0.0, 0.0],
            # The page builds its camera panels from these keys, listed from
            # its first load, and matches incoming WebRTC tracks to them by
            # stream id.
            camera_views=self._views_of(video_sources),
        )
        self._teleop = teleop_xr.Teleop(self._settings, video_sources=video_sources)
        self._teleop.subscribe(self._on_xr_update)

        self._pages = OpenPages(self._teleop.app)
        self._server = uvicorn.Server(
            uvicorn.Config(
                self._pages,
                http=_PageConnection,
                host=host,
                port=port,
                ssl_certfile=str(tls_cert_path),
                ssl_keyfile=str(tls_key_path),
                # Connection lines are the only visibility into browser-side
                # failures; the runscript drains stderr.
                log_level="info",
            )
        )

    def _views_of(self, sources: Mapping[str, VideoSource]) -> dict[str, ViewConfig]:
        """One panel per named source; the session's own float above the
        cameras' row."""
        return {name: ViewConfig(raised=name in self._own_sources) for name in sources}

    def _on_xr_update(self, _pose, message) -> None:
        devices = (message or {}).get("devices") or []
        hands = parse_hands(devices)
        in_session = bool(hands) or head_tracked(devices)
        with self._lock:
            if in_session:
                self._latest = XrFrame(
                    received_monotonic_s=MACHINE_CLOCK.monotonic(), hands=hands
                )
            elif self._latest is not None:
                # The session is over: its last grip is let go at once, not
                # once the frame that carried it is stale.
                self._latest = replace(self._latest, hands={})

    def latest(self) -> XrFrame | None:
        """The newest frame that a headset session sent, None before the
        first. It carries no hand once the page sends frames without a
        session."""
        with self._lock:
            return self._latest

    def page_open(self) -> bool:
        """Whether a browser has the page open."""
        return self._pages.any()

    def serve(self, router: APIRouter) -> None:
        """Serve `router` ahead of every route teleop_xr mounts, from the
        next start on."""
        include_router_first(self._teleop.app, router)

    def show_views(self, views: Mapping[str, VideoSource]) -> None:
        """Show the session's own sources and `views` alone, on every page:
        each page in session is told its panels again and its video restarts
        on their tracks, and a page that connects later is told them at
        connect. Applied on the server's loop, between the page messages
        teleop_xr handles there; a server that is not serving has no page to
        show them on."""
        loop = self._server_loop()
        if loop is None:
            return
        sources = {**self._own_sources, **views}
        shown = asyncio.run_coroutine_threadsafe(
            self._teleop.replace_video_sources(sources, self._views_of(sources)), loop
        )
        shown.add_done_callback(_log_failure)

    def _server_loop(self) -> asyncio.AbstractEventLoop | None:
        """The loop the server runs on, None before it serves or after it
        stopped."""
        servers = self._server.servers if self._server.started else []
        loop = servers[0].get_loop() if servers else None
        return loop if loop is not None and not loop.is_closed() else None

    def start(self) -> None:
        """Serve on a thread, returning once the server is actually up.

        Raises when it dies or never binds: a node that looks healthy while
        nothing listens is undiagnosable from the headset. Blocks briefly, so
        call it off the event loop.
        """
        thread = threading.Thread(
            target=self._server.run, name="xr-commander-http", daemon=True
        )
        self._thread = thread
        thread.start()
        if wait_until_started(
            lambda: self._server.started, thread.is_alive, _SERVER_START_TIMEOUT_S
        ):
            return
        # A hung bind must not leave a daemon thread holding the port.
        self.stop()
        raise RuntimeError(
            "WebXR server failed to start on "
            f"{self._server.config.host}:{self._server.config.port} "
            "(port already in use, or unreadable TLS material?)"
        )

    def bound_address(self) -> tuple[str, int]:
        """The address the server's listener bound, as the operating system
        reports it: what the node announces as its page endpoint. Valid once
        `start` returned."""
        host, port = self._server.servers[0].sockets[0].getsockname()[:2]
        return host, port

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=_SERVER_STOP_TIMEOUT_S)
            if self._thread.is_alive():
                log("WebXR server thread did not stop inside the join window")
