import asyncio

import pytest

from tests.helpers import settle
from xr_commander.open_pages import SOCKET_PATH, OpenPages
from xr_commander.robot_choice import EVENTS_PATH


class HeldApp:
    """An ASGI app that holds each connection until the test ends it."""

    def __init__(self) -> None:
        self.held: list[asyncio.Future] = []

    async def __call__(self, scope, receive, send) -> None:
        end = asyncio.get_running_loop().create_future()
        self.held.append(end)
        await end


async def open_connection(pages: OpenPages, path: str) -> asyncio.Task:
    kind = "websocket" if path == SOCKET_PATH else "http"
    connection = asyncio.create_task(pages({"type": kind, "path": path}, None, None))
    await settle()
    return connection


@pytest.mark.parametrize("path", [EVENTS_PATH, SOCKET_PATH])
async def test_a_page_is_open_while_it_holds_a_connection(path):
    app = HeldApp()
    pages = OpenPages(app)
    assert not pages.any()

    connection = await open_connection(pages, path)
    assert pages.any()

    app.held[0].set_result(None)
    await connection
    assert not pages.any()


async def test_one_of_two_pages_that_closes_leaves_the_other_open():
    app = HeldApp()
    pages = OpenPages(app)
    laptop = await open_connection(pages, EVENTS_PATH)
    headset = await open_connection(pages, EVENTS_PATH)

    app.held[0].set_result(None)
    await laptop
    assert pages.any()

    app.held[1].set_result(None)
    await headset
    assert not pages.any()


async def test_a_connection_that_fails_or_is_cancelled_is_held_no_more():
    app = HeldApp()
    pages = OpenPages(app)
    failed = await open_connection(pages, SOCKET_PATH)
    cancelled = await open_connection(pages, SOCKET_PATH)

    app.held[0].set_exception(ConnectionResetError())
    cancelled.cancel()
    ended = await asyncio.gather(failed, cancelled, return_exceptions=True)
    assert [type(end) for end in ended] == [
        ConnectionResetError,
        asyncio.CancelledError,
    ]
    assert not pages.any()


async def test_a_request_that_loads_a_part_of_the_page_opens_nothing():
    pages = OpenPages(HeldApp())
    for path in ("/", "/config", "/robot", "/_next/static/chunks/main.js"):
        connection = await open_connection(pages, path)
        assert not pages.any()
        connection.cancel()


async def test_the_servers_own_lifespan_opens_nothing():
    app = HeldApp()
    pages = OpenPages(app)
    lifespan = asyncio.create_task(pages({"type": "lifespan"}, None, None))
    await settle()
    assert len(app.held) == 1 and not pages.any()
    lifespan.cancel()
