import pytest
from aiohttp.test_utils import TestClient, TestServer

from brain_lease.api import build_app, is_loopback, is_loopback_host_header
from brain_lease.keeper import LeaseKeeper

from fakes import ME, OTHER, FakeDaemon


async def client_of(daemon: FakeDaemon, token: str | None = None) -> TestClient:
    keeper = LeaseKeeper(daemon.port(), instance=ME, core_node="cn-test", clock=lambda: 5.0)
    keeper.goal_started()
    client = TestClient(TestServer(build_app(keeper, token), host="127.0.0.1"))
    await client.start_server()
    return client


async def test_hold_then_release_over_http():
    daemon = FakeDaemon()
    client = await client_of(daemon)
    try:
        response = await client.post("/hold", json={"robot": "alpha", "name": "brain task t1"})
        assert response.status == 200
        body = await response.json()
        assert body["robot"] == "alpha" and body["open"] is True and body["holder"] == ME
        status = await (await client.get("/status")).json()
        assert status["held"]["alpha"]["name"] == "brain task t1"
        response = await client.post("/release", json={"robot": "alpha", "name": "brain task t1"})
        assert response.status == 200 and (await response.json())["released"] is True
        assert daemon.leases == {}
    finally:
        await client.close()


async def test_renew_answers_the_lease_and_410_once_it_ended():
    daemon = FakeDaemon()
    client = await client_of(daemon)
    try:
        await client.post("/hold", json={"robot": "alpha", "name": "t1", "ttl_s": 10})
        response = await client.post("/renew", json={"robot": "alpha", "name": "t1"})
        assert response.status == 200 and (await response.json())["ttl_s"] == 10.0
        await client.post("/release", json={"robot": "alpha", "name": "t1"})
        response = await client.post("/renew", json={"robot": "alpha", "name": "t1"})
        assert response.status == 410
        assert (await response.json())["message"] == "the lease of robot `alpha` is not held: released by t1"
    finally:
        await client.close()


async def test_a_lease_of_another_client_gives_409_leased():
    daemon = FakeDaemon()
    daemon.leases["alpha"] = [OTHER, "run 7", True]
    client = await client_of(daemon)
    try:
        response = await client.post("/hold", json={"robot": "alpha", "name": "t1"})
        assert response.status == 409
        body = await response.json()
        assert body["kind"] == "leased" and OTHER in body["message"]
    finally:
        await client.close()


async def test_a_body_that_is_not_an_object_is_a_bad_request():
    client = await client_of(FakeDaemon())
    try:
        for data in (b"not json", b"[1]"):
            response = await client.post("/hold", data=data, headers={"Content-Type": "application/json"})
            assert response.status == 400
    finally:
        await client.close()


async def test_the_token_guards_every_route_but_health():
    client = await client_of(FakeDaemon(), token="s3cret")
    try:
        assert (await client.post("/hold", json={"robot": "alpha", "name": "t1"})).status == 401
        assert (await client.get("/status")).status == 401
        assert (await client.get("/health")).status == 200
        response = await client.post(
            "/hold", json={"robot": "alpha", "name": "t1"}, headers={"Authorization": "Bearer s3cret"}
        )
        assert response.status == 200
    finally:
        await client.close()


@pytest.mark.parametrize(
    ("host", "loopback"),
    [("127.0.0.1", True), ("::1", True), ("localhost", True), ("0.0.0.0", False), ("10.0.0.2", False), ("example.org", False)],
)
def test_only_a_loopback_address_is_served(host, loopback):
    assert is_loopback(host) is loopback


async def test_a_post_that_is_not_json_is_refused_with_415_and_changes_nothing():
    # A web page sends a text/plain or form POST with no preflight.
    daemon = FakeDaemon()
    client = await client_of(daemon)
    try:
        assert (await client.post("/hold", json={"robot": "alpha", "name": "t1"})).status == 200
        calls = len(daemon.calls)
        for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x"):
            for path in ("/release", "/hold", "/renew"):
                response = await client.post(
                    path, data=b'{"robot": "alpha", "name": "t1"}', headers={"Content-Type": content_type}
                )
                assert response.status == 415, (path, content_type)
        response = await client.post("/release", data=b'{"robot": "alpha"}')
        assert response.status == 415
        assert len(daemon.calls) == calls and daemon.leases["alpha"][0] == ME
        response = await client.post(
            "/release", data=b'{"robot": "alpha"}', headers={"Content-Type": "application/json; charset=utf-8"}
        )
        assert response.status == 200 and (await response.json())["released"] is True
    finally:
        await client.close()


async def test_a_request_with_an_origin_header_is_refused_with_403():
    daemon = FakeDaemon()
    client = await client_of(daemon)
    try:
        origin = {"Origin": "https://example.org"}
        assert (await client.post("/hold", json={"robot": "alpha", "name": "t1"}, headers=origin)).status == 403
        assert (await client.get("/status", headers=origin)).status == 403
        assert (await client.get("/health", headers={"Origin": "null"})).status == 403
        assert daemon.calls == []
    finally:
        await client.close()


async def test_a_host_that_is_not_a_loopback_name_is_refused_with_403():
    # DNS rebinding: a page of evil.example whose name now resolves to
    # 127.0.0.1 sends its own Host.
    daemon = FakeDaemon()
    client = await client_of(daemon)
    try:
        for host in ("evil.example:8911", "evil.example", "10.0.0.2:8911"):
            assert (await client.get("/status", headers={"Host": host})).status == 403, host
        response = await client.post("/hold", json={"robot": "alpha", "name": "t1"}, headers={"Host": "evil.example"})
        assert response.status == 403
        assert daemon.calls == []
        for host in ("127.0.0.1:8911", "localhost", "[::1]:8911"):
            assert (await client.get("/health", headers={"Host": host})).status == 200, host
    finally:
        await client.close()


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("127.0.0.1", True),
        ("127.0.0.1:8911", True),
        ("localhost", True),
        ("LOCALHOST:8911", True),
        ("[::1]", True),
        ("[::1]:8911", True),
        (None, False),
        ("", False),
        ("127.0.0.1.evil.example", False),
        ("localhost.evil.example:8911", False),
        ("127.0.0.1:", False),
        ("127.0.0.1:89x1", False),
        ("[::1]x", False),
        ("::1", False),
        ("0.0.0.0:8911", False),
        ("evil.example", False),
    ],
)
def test_only_a_loopback_host_header_is_allowed(host, allowed):
    assert is_loopback_host_header(host) is allowed
