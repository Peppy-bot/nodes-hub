# brain_lease

A lease holder for a local program that moves robots over the MCP endpoint of
the stack, such as the Intelligence Brain (`public-peppy-libs/intelligence_brain`).

MCP servers hold no robot lease: the robots' endpoint asks the daemon
(`robot_leases.check_move`) before each call that moves a robot, and the
daemon allows it when no client holds the lease of the robot or when the
lease is open. A program that drives a robot over MCP for a whole task asks
this node to hold the lease of the robot for the task. The node takes the
lease under the name of the task and opens it at once:

- the calls of the robots' MCP endpoint on the robot pass the move check;
- every client that takes a lease of its own is refused with `leased`, and the
  refusal names `brain_lease_inst` and the name of the task: a workflow run of
  the workflow director, the applier of worlds (`world.apply`, `world.reset`,
  `world.run`), `stack.join` under the robot's name and `stack.remove` of it;
- `peppy fleet list` shows the lease.

An open lease does not stop a client that moves the robot with no lease of its
own: another MCP client of the robots' endpoint, `peppy node call`, and the
headset of `xr_commander`, which drives a robot under an open lease with no
lease of its own (its take-over of a suspended run). The node gives a program
ownership against the other lease holders, not against those clients.

A lease of the node ends at its release, at a halt, at a new launch, and when
the node stops or its `lease` goal ends: the daemon ends the leases of a holder
that is gone.

## HTTP API

The node serves on `http_host:http_port`, `127.0.0.1:8911` by default. Any
address that is not a loopback address stops the node at its start.

| Route | Body | Answer |
|---|---|---|
| `POST /hold` | `{"robot", "name", "ttl_s"?}` | 200 with the lease (`robot`, `name`, `open`, `holder`, `expires_unix`). 409 with `kind` `leased` when another client holds the lease (the message names the holder and its lease name), `halted` during a halt, or `held_by_another_task` when this node holds the lease for another name. 503 while the node has no `lease` goal or the daemon is silent. |
| `POST /renew` | `{"robot", "name", "ttl_s"?}` | 200 with the lease, whose time to live starts again. 410 when the node holds no lease of the robot, with how its last lease ended: a renewal never takes a lease again. 409 when the lease held has another name. |
| `POST /release` | `{"robot", "name"?}` | 200 with `released` true, or false with the reason (how the last lease of the robot ended). 409 when `name` is not the name of the lease held. |
| `GET /status` | | The holder, the state of the `lease` goal, the leases held, how the last lease of each robot ended, and the fleet listing (the halt and every lease). |
| `GET /health` | | 200 while the node answers. |

A hold under the name of the lease held answers that lease again, and with no
`ttl_s` it keeps the time to live of the lease. A hold with `ttl_s` gives the
lease a time to live: the client renews it with `POST /renew` before that time
passes, and the node releases a lease whose client stopped
renewing it, so that a client that dies before its release does not keep the
robot. A token in
`token_file`, or else in `BRAIN_LEASE_TOKEN` in the environment of the node,
makes every route but `/health` need `Authorization: Bearer <token>`.

With or without a token, the node refuses what a web page in a browser on
the machine can send: a request with an `Origin` header (403), a `Host` that
is not `127.0.0.1`, `localhost` or `[::1]` (with or without a port; 403,
against DNS rebinding), and a POST whose `Content-Type` is not
`application/json` (415).

## In a launcher

The node runs on the coordinator, outside any copy. Its daemon target `fleet`
needs a scope with `lease` (which gives `take`, `release`, `offer`, `open` and
`close`) and `list`:

```json5
{
  source: { name: "brain_lease", tag: "v1" },
  instances: [
    {
      instance_id: "brain_lease_inst",
      arguments: { http_port: 8911 },
      daemon_scopes: { fleet: { members: ["list", "lease"] } },
    },
  ],
}
```

`launchers-hub/mcp/fragments/brain_lease.json5` is this deployment.

## Tests

```bash
peppy node sync          # generates .peppy/libs
uv run --frozen pytest -q
```

The tests drive the lease rules, the HTTP API and the `lease` goal against a
fake daemon, with no messaging.
