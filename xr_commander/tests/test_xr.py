import asyncio
import contextlib
import json
import socket
import ssl
import threading

import teleop_xr
from teleop_xr.config import TeleopSettings, ViewConfig
from websockets.asyncio.client import connect

from tests.helpers import (
    FORM,
    FakeRobots,
    asgi_request,
    controller,
    eventually,
    frontend_app,
)
from xr_commander import robot_choice, tls
from xr_commander.devices import Hand
from xr_commander.open_pages import SOCKET_PATH
from xr_commander.task_page import PATH, TaskLabel, build_router
from xr_commander.xr import XrSession, include_router_first, wait_until_started


def test_a_router_added_first_outranks_the_frontend_mount(tmp_path):
    label = TaskLabel()
    app = frontend_app(tmp_path)
    include_router_first(app, build_router(label))

    assert asgi_request(app, "GET", PATH).status == 200
    posted = asgi_request(
        app, "POST", PATH, body=b"task=stack+the+blocks", headers=FORM
    )
    assert posted.status == 303
    assert label.current() == "stack the blocks"


def test_appending_the_router_instead_would_be_shadowed(tmp_path):
    # Guards the fix above: without the ordering the mount answers first and
    # the page is unreachable.
    app = frontend_app(tmp_path)
    app.include_router(build_router(TaskLabel()))

    assert asgi_request(app, "GET", PATH).status == 404


def test_the_frontend_still_answers_everything_else(tmp_path):
    # Only the page's own path is taken; the mount keeps the rest.
    (tmp_path / "index.html").write_text("<!doctype html>frontend")
    app = frontend_app(tmp_path)
    include_router_first(app, build_router(TaskLabel()))

    served = asgi_request(app, "GET", "/index.html")
    assert served.status == 200
    assert "frontend" in served.body


def test_the_wait_returns_once_the_server_reports_started():
    reports = iter([False, False, True])
    assert wait_until_started(lambda: next(reports), lambda: True, 1.0, tick_s=0.0)


def test_a_dead_server_thread_ends_the_wait_early():
    assert not wait_until_started(lambda: False, lambda: False, 30.0, tick_s=0.0)


def test_the_deadline_bounds_a_server_that_never_starts():
    assert not wait_until_started(lambda: False, lambda: True, 0.05, tick_s=0.0)


def test_a_panel_change_is_shown_on_the_running_servers_loop(tmp_path):
    # The server handles its pages on its own loop in its own thread; the
    # change runs there, between the page messages, never on the caller's,
    # through the fork's own method, with the session's own panel raised
    # above the cameras' row.
    cert, key = tls.ensure_certificate(tmp_path)
    status = object()
    session = XrSession(
        host="127.0.0.1",
        port=0,
        tls_cert_path=cert,
        tls_key_path=key,
        video_sources={"status": status},
    )
    shown: list[tuple[asyncio.AbstractEventLoop, int, dict, dict]] = []
    done = threading.Event()
    replace = session._teleop.replace_video_sources

    async def record(sources, views):
        shown.append(
            (asyncio.get_running_loop(), threading.get_ident(), sources, views)
        )
        await replace(sources, views)
        done.set()

    session._teleop.replace_video_sources = record
    session.start()
    try:
        chest = object()
        session.show_views({"chest": chest})
        assert done.wait(5.0)
        ((loop, thread, sources, views),) = shown
        assert loop is session._server_loop()
        assert thread != threading.get_ident()
        assert sources == {"status": status, "chest": chest}
        assert views == {"status": ViewConfig(raised=True), "chest": ViewConfig()}
        # The next page to load is told the views, the session's own raised.
        told = json.loads(asgi_request(session._teleop.app, "GET", "/config").body)
        assert {
            name: view["raised"] for name, view in told["camera_views"].items()
        } == {
            "status": True,
            "chest": False,
        }
    finally:
        session.stop()
    # Stopped, there is no page to show a change on.
    session.show_views({})
    assert len(shown) == 1


def test_the_installed_teleop_xr_offers_what_the_session_uses():
    # The fork's surface the session is built on; a drift fails here, ahead
    # of node boot.
    assert ViewConfig(raised=True).raised and ViewConfig().device is None
    teleop = teleop_xr.Teleop(
        TeleopSettings(camera_views={"status": ViewConfig(raised=True)})
    )
    served = asgi_request(teleop.app, "GET", "/config")
    assert served.status == 200
    assert json.loads(served.body)["camera_views"]["status"]["raised"] is True


@contextlib.asynccontextmanager
async def serving(tmp_path):
    """A session that serves its page on this machine alone, with the Robot
    card's routes as the node mounts them, and a way to reach it: the TLS
    context of a browser that accepted the node's certificate."""
    cert, key = tls.ensure_certificate(tmp_path)
    session = XrSession(
        host="127.0.0.1",
        port=0,
        tls_cert_path=cert,
        tls_key_path=key,
        video_sources={},
    )
    robots = FakeRobots(["alpha"], "alpha")
    states = robot_choice.RobotStates(robots, state_of=lambda _: "free")
    session.serve(robot_choice.build_router(robots, states))
    trusting = ssl.create_default_context(cafile=str(cert))
    trusting.check_hostname = False
    await asyncio.to_thread(session.start)
    try:
        yield session, trusting
    finally:
        states.close()
        await asyncio.to_thread(session.stop)


@contextlib.asynccontextmanager
async def loaded_page(session, trusting):
    """A browser that loaded the page: it follows the Robot card's events
    until it closes the page."""
    reader, writer = await asyncio.open_connection(
        *session.bound_address(), ssl=trusting
    )
    try:
        request = f"GET {robot_choice.EVENTS_PATH} HTTP/1.1\r\nHost: headset\r\n\r\n"
        writer.write(request.encode())
        await asyncio.wait_for(reader.readuntil(b"data: "), 10.0)
        yield
    finally:
        writer.close()


@contextlib.asynccontextmanager
async def started_page(session, trusting):
    """A page whose wearer pressed Start: its socket, as a function that
    sends frames of these devices and returns once the server read them."""
    host, port = session.bound_address()
    async with connect(
        f"wss://{host}:{port}{SOCKET_PATH}", ssl=trusting, proxy=None
    ) as page:

        async def send_frames(devices, count=3) -> None:
            frame = {"type": "xr_state", "client_id": "headset"}
            for _ in range(count):
                await page.send(json.dumps({**frame, "data": {"devices": devices}}))
            await page.send(
                json.dumps({"type": "control_check", "client_id": "headset"})
            )
            async with asyncio.timeout(10.0):
                while json.loads(await page.recv())["type"] != "control_status":
                    pass

        yield send_frames


def head_at(height: float) -> dict:
    """The head in a page's frame, in WebXR's axes: y is up."""
    return {
        "role": "head",
        "handedness": "none",
        "pose": {
            "position": {"x": 0.0, "y": height, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
    }


def untracked_controller(handedness: str) -> dict:
    """A controller as the page sends it before its session starts."""
    device = controller(handedness)
    del device["gamepad"]
    return device


async def test_a_page_is_open_from_its_load_until_the_browser_closes_it(tmp_path):
    async with serving(tmp_path) as (session, trusting):
        assert not session.page_open()
        async with loaded_page(session, trusting):
            assert session.page_open()
            assert session.latest() is None
        await eventually(lambda: not session.page_open(), "the page closes")


async def test_one_page_that_closes_leaves_the_other_open(tmp_path):
    async with serving(tmp_path) as (session, trusting):
        async with loaded_page(session, trusting):
            async with started_page(session, trusting):
                assert len(session._server.server_state.connections) == 2
            await eventually(
                lambda: len(session._server.server_state.connections) == 1,
                "the started page closes",
            )
            assert session.page_open()
        await eventually(lambda: not session.page_open(), "both pages close")


async def test_a_session_starts_with_its_first_tracked_frame(tmp_path):
    async with (
        serving(tmp_path) as (session, trusting),
        started_page(session, trusting) as send_frames,
    ):
        assert session.page_open()
        # The press on Start, while the browser asks for its permission.
        waiting = [
            head_at(0.0),
            untracked_controller("left"),
            untracked_controller("right"),
        ]
        await send_frames(waiting)
        assert session.latest() is None
        # The session, its controllers put away.
        await send_frames([head_at(1.6)])
        headset_alone = session.latest()
        assert headset_alone is not None and not headset_alone.hands
        # A hand that is tracked counts, wherever the head is.
        await send_frames([head_at(0.0), controller("right", squeezing=True)])
        frame = session.latest()
        assert frame.hand(Hand.RIGHT).squeezing
        # The session ends with the grip held: the hand is let go at once, and
        # the page's frames do not count as the session's.
        await send_frames(waiting)
        ended = session.latest()
        assert not ended.hands
        assert ended.received_monotonic_s == frame.received_monotonic_s


async def test_a_connection_ends_when_the_browsers_machine_falls_silent(tmp_path):
    async with (
        serving(tmp_path) as (session, trusting),
        loaded_page(session, trusting),
    ):
        (connection,) = session._server.server_state.connections
        held = connection.transport.get_extra_info("socket")
        assert held.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
        for option, value in (
            (socket.TCP_KEEPIDLE, 10),
            (socket.TCP_KEEPINTVL, 5),
            (socket.TCP_USER_TIMEOUT, 25_000),
        ):
            assert held.getsockopt(socket.IPPROTO_TCP, option) == value
