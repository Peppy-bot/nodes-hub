"""The render products that the camera rigs of the robots render through."""

class RenderProducts:
    """Lends a render product to each camera of a rig. One that comes back is
    paused, and the next camera of its size renders through it, so the engine
    holds as many as were ever lent at once.

    None is destroyed. Replicator's destroy() turns off Fabric's handling of
    USD changes while it removes the product's prim (its workaround for
    NVBUG-5651075), and the next prim that then leaves the stage, such as a
    robot, takes everything on the stage off every picture."""

    def __init__(self) -> None:
        self._idle: dict[tuple[int, int], list] = {}

    def lend(self, camera_path: str, size: tuple[int, int]):
        """A render product of `size` that renders the camera at
        `camera_path`."""
        idle = self._idle.get(size)
        if idle:
            render_product = idle.pop()
            render_product.hydra_texture.set_camera_path(camera_path)
            return render_product

        import omni.replicator.core as rep  # pylint: disable=E0401

        # Replicator hands out the product it already holds for a camera's
        # path, which an idle one keeps until it is lent again.
        return rep.create.render_product(camera_path, size, force_new=True)

    def take_back(self, render_product, size: tuple[int, int]) -> None:
        """Pauses a render product and keeps it for the next camera."""
        set_updates_enabled(render_product, False)
        self._idle.setdefault(size, []).append(render_product)


def set_updates_enabled(render_product, enabled: bool) -> bool:
    """Whether the render product could be told to render, or to stop."""
    hydra_texture = getattr(render_product, "hydra_texture", None)
    setter = getattr(hydra_texture, "set_updates_enabled", None)
    if setter is None:
        return False
    setter(enabled)
    return True
