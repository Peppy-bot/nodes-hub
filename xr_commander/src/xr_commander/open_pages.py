"""Whether a browser has the headset page open, told by the connections that
the page holds.

A page follows the Robot card's event stream (`robot_choice`) from its load
until it closes. It opens teleop_xr's socket at the press on Start, and keeps
it once the session ended. A page that holds either one is open.
"""

from __future__ import annotations

from typing import Any

from xr_commander.robot_choice import EVENTS_PATH

SOCKET_PATH = "/ws"
_HELD_PATHS = frozenset({EVENTS_PATH, SOCKET_PATH})


class OpenPages:
    """The ASGI app that serves the page, with the connections that the pages
    hold on it counted. The app runs on the server's loop; `any` is read from
    the node's."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._held = 0

    def any(self) -> bool:
        return self._held > 0

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("path") not in _HELD_PATHS:
            await self._app(scope, receive, send)
            return
        self._held += 1
        try:
            await self._app(scope, receive, send)
        finally:
            self._held -= 1
