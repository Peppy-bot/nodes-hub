"""The HTTP API of the node, on a loopback address.

- `POST /hold` `{"robot", "name", "ttl_s"?}`: take the lease of the robot
  under the name and open it; with `ttl_s`, the node releases the lease when
  no renewal comes within `ttl_s` seconds. 200 with the lease; 409 when
  another client holds the lease (`kind` `leased`, the message names the
  holder and its lease name), during a halt (`kind` `halted`), or when this
  node holds the lease for another name; 503 while the node has no running
  lease goal or the daemon is silent.
- `POST /renew` `{"robot", "name", "ttl_s"?}`: the time to live of the lease
  held under the name starts again. 200 with the lease; 410 when the node
  holds no lease of the robot, with how its last lease ended; 409 when the
  lease held has another name.
- `POST /release` `{"robot", "name"?}`: release the lease of the robot. 200
  with `released` true, or false and the reason when the node holds no lease
  of the robot (with how its last lease ended); 409 when `name` is not the
  name of the lease held.
- `GET /status`: the holder, the lease goal, the leases that the node holds,
  how the last lease of each robot ended, and the fleet listing.
- `GET /health`: the node answers; needs no token.

With a token, every route but `/health` needs `Authorization: Bearer <token>`.
"""

from __future__ import annotations

import hmac
import ipaddress
import json

from aiohttp import web

from brain_lease.keeper import HoldError, LeaseKeeper


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def build_app(keeper: LeaseKeeper, token: str | None) -> web.Application:
    @web.middleware
    async def auth(request: web.Request, handler):
        if token and request.path != "/health":
            expected = f"Bearer {token}".encode()
            if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), expected):
                return web.json_response({"error": "unauthorized", "message": "a bearer token is required"}, status=401)
        return await handler(request)

    async def body_of(request: web.Request) -> dict:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HoldError(400, "bad_request", "the body must be JSON") from None
        if not isinstance(body, dict):
            raise HoldError(400, "bad_request", "the body must be an object")
        return body

    def failed(error: HoldError) -> web.Response:
        return web.json_response(error.to_dict(), status=error.status)

    async def hold(request: web.Request) -> web.Response:
        try:
            body = await body_of(request)
            lease = await keeper.hold(body.get("robot"), body.get("name"), body.get("ttl_s"))
        except HoldError as error:
            return failed(error)
        return web.json_response({**lease.to_dict(), "holder": keeper.instance, "holder_core_node": keeper.core_node})

    async def renew(request: web.Request) -> web.Response:
        try:
            body = await body_of(request)
            lease = await keeper.renew(body.get("robot"), body.get("name"), body.get("ttl_s"))
        except HoldError as error:
            return failed(error)
        return web.json_response(lease.to_dict())

    async def release(request: web.Request) -> web.Response:
        try:
            body = await body_of(request)
            released = await keeper.release(body.get("robot"), body.get("name"))
        except HoldError as error:
            return failed(error)
        return web.json_response(released)

    async def status(request: web.Request) -> web.Response:
        return web.json_response(await keeper.status())

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "goal": keeper.goal})

    app = web.Application(middlewares=[auth], client_max_size=64 * 1024)
    app.add_routes(
        [
            web.post("/hold", hold),
            web.post("/renew", renew),
            web.post("/release", release),
            web.get("/status", status),
            web.get("/health", health),
        ]
    )
    return app
