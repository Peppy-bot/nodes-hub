"""The slow half of a split-compute manipulation stack.

Plans over tens of seconds against a camera and an executor that typically run
on another machine. It thinks at roughly 1 Hz, so a WAN round trip costs it a
small fraction of its own cycle: latency is nearly free here, which is what
makes it the half that can move to a datacenter.

A mock in the shape of a large vision-language-action model: it runs no
inference and needs no weights, so what it demonstrates is the wiring, the
placement, and the lifecycle across a machine boundary. What it does reproduce
faithfully is the shape of the real thing. It reads the same camera the policy
reads, named identically, it plans two orders of magnitude slower than the
control loop, and it has no way to touch an actuator, so nothing it does can
stall the robot.
"""

import asyncio

import peppygen.clock
from peppygen import NodeBuilder, NodeRunner
from peppygen.consumed_topics.deliberation import situation
from peppygen.consumed_topics.scene import video_stream
from peppygen.emitted_topics.deliberation import subgoal
from peppygen.parameters import Parameters
from peppygen.write_access import deliberation as executor_access
from peppylib import NoWriteAccess

# Where each subgoal's target stands in the frame of the latest picture, the
# camera's optical frame, which looks along +Z: on the optical axis, this far
# (m) ahead of the camera, in the middle of the view.
TARGET_AHEAD_M = 0.5


class Scene:
    """The planner's view of the world, written by its two subscriptions."""

    def __init__(self) -> None:
        self.frames_seen = 0
        # The header of the latest picture, None before the first: a subgoal
        # planned from the scene names its frame and its time, and the executor
        # places its target by its own tree at that time.
        self.latest_picture: video_stream.MessageHeader | None = None
        self.escalations = 0
        # Which subgoal the executor last reported servoing on. Read from its
        # own echo rather than assumed from what was published: a subgoal that
        # was delivered is not necessarily one that was adopted, and one that was
        # adopted can still lapse on the executor's staleness bound.
        self.adopted_subgoal_id = 0


async def watch_scene(node_runner: NodeRunner, scene: Scene) -> None:
    """Consumes the camera.

    The producer link this reads is bound to the same camera instance the
    reactive policy reads locally, and both name it identically. That the
    camera is on another machine appears nowhere in this node: placement is
    declared once, on the instance.
    """
    subscription = await video_stream.subscribe(node_runner)

    while True:
        received = await subscription.next()
        if received is None:
            break
        producer, message = received
        scene.frames_seen += 1
        scene.latest_picture = message.header
        if scene.frames_seen == 1:
            print(
                f"[deliberative_planner] first frame received across the boundary "
                f"from {producer.core_node}/{producer.instance_id}: "
                f"{message.width}x{message.height} {message.encoding}",
                flush=True,
            )


async def watch_executor(node_runner: NodeRunner, scene: Scene) -> None:
    subscription = await situation.subscribe(node_runner)

    while True:
        received = await subscription.next()
        if received is None:
            break
        _executor, message = received
        scene.adopted_subgoal_id = message.active_subgoal_id
        if message.escalated:
            scene.escalations += 1


async def plan(
    params: Parameters,
    node_runner: NodeRunner,
    instance_clock: peppygen.clock.PeppyClock,
    scene: Scene,
) -> None:
    """Publishes a subgoal per planning cycle, a step of the instance's
    clock, once a picture has arrived.

    Each subgoal's target is a point in the frame of the latest picture, at
    that picture's time, as a planner that reasons from the scene gives it:
    TARGET_AHEAD_M along the camera's view. The write access of the executor
    comes with the link: planning waits for it, and goes on by itself once an
    executor that stopped is back.
    """
    executor = executor_access.bound_producer(node_runner)
    publisher = await subgoal.declare_publisher(node_runner)
    steps = instance_clock.steps(1.0 / params.plan_rate_hz)
    print(
        f"[deliberative_planner] planning at {params.plan_rate_hz} Hz "
        f"over a {params.horizon_s}s horizon for executor "
        f"{executor.core_node}/{executor.instance_id}",
        flush=True,
    )

    # Numbered from 1 so that 0 stays available to the executor as "nothing is
    # authoritative" in `situation.active_subgoal_id`. Consecutive subgoals
    # always carry different ids, which is what lets a reader tell a newly
    # adopted subgoal from a redelivery of the previous one.
    subgoal_id = 0
    while await executor_access.wait_linked(node_runner, executor):
        await steps.next_step()
        picture = scene.latest_picture
        if picture is None:
            continue
        target = subgoal.MessageTarget(
            frame=picture.frame,
            timestamp=picture.timestamp,
            position=[0.0, 0.0, TARGET_AHEAD_M],
        )
        message = subgoal.build_message(
            instance_clock.now(), subgoal_id + 1, target, params.horizon_s
        )
        try:
            await publisher.publish(executor, message)
        except NoWriteAccess:
            # The executor ended during the wait for this step.
            continue
        subgoal_id += 1
        print(
            f"[deliberative_planner] subgoal {subgoal_id} target={target.position} "
            f"in {target.frame} (frames={scene.frames_seen}, "
            f"escalations={scene.escalations}, "
            f"executor_on={scene.adopted_subgoal_id or 'none'})",
            flush=True,
        )


async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
    scene = Scene()
    # The instance's clock, which the planning cycle steps on and stamps with.
    instance_clock = await peppygen.clock.init(node_runner)

    async def announce_shutdown():
        print("[deliberative_planner] Shutdown signal received", flush=True)

    node_runner.on_shutdown(announce_shutdown)

    return [
        asyncio.create_task(watch_scene(node_runner, scene)),
        asyncio.create_task(watch_executor(node_runner, scene)),
        asyncio.create_task(plan(params, node_runner, instance_clock, scene)),
    ]


def main():
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
