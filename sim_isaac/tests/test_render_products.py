"""Tests for the render products lent to the camera rigs: which one a camera
gets, and that none is destroyed. A stand-in takes the place of Replicator."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from render_products import RenderProducts  # noqa: E402

_SMALL, _LARGE = (640, 400), (1280, 720)


@pytest.fixture
def create(monkeypatch):
    """Stands in for rep.create.render_product: a product of its own per call."""
    core = ModuleType("omni.replicator.core")
    core.create = Mock()
    core.create.render_product.side_effect = lambda *_args, **_kwargs: Mock()
    replicator = ModuleType("omni.replicator")
    replicator.core = core
    omni = ModuleType("omni")
    omni.replicator = replicator
    for module in (omni, replicator, core):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return core.create.render_product


def test_cameras_lent_to_at_once_render_through_products_of_their_own(create):
    products = RenderProducts()

    assert products.lend("/World/a/left", _SMALL) is not products.lend("/World/a/right", _SMALL)

    # Forced, since Replicator otherwise hands out the product it holds for a path.
    assert create.mock_calls == [
        call("/World/a/left", _SMALL, force_new=True),
        call("/World/a/right", _SMALL, force_new=True),
    ]


def test_a_product_that_comes_back_is_paused_and_renders_the_next_camera_of_its_size(create):
    products = RenderProducts()
    product = products.lend("/World/a/left", _SMALL)

    products.take_back(product, _SMALL)
    assert product.hydra_texture.mock_calls == [call.set_updates_enabled(False)]

    assert products.lend("/World/b/chest", _LARGE) is not product
    assert products.lend("/World/b/left", _SMALL) is product
    assert product.hydra_texture.mock_calls[1:] == [call.set_camera_path("/World/b/left")]
    assert create.call_count == 2


def test_robots_that_come_and_go_hold_no_more_products_than_stood_at_once(create):
    products = RenderProducts()
    for robot in range(5):
        lent = [products.lend(f"/World/{robot}/{side}", _SMALL) for side in ("left", "right")]
        for product in lent:
            products.take_back(product, _SMALL)

    assert create.call_count == 2
    assert not any(product.destroy.called for product in lent)
