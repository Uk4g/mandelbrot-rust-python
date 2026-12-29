"""Navigation and background computations in the zoom viewer."""

from concurrent.futures import wait
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pytest

import zoom


def failed_image(window, max_iter):
    """Fail in the worker thread before returning any pixels."""
    raise RuntimeError("image computation failed")


def select(viewer):
    """Draw a rectangle in the current view."""
    viewer.on_select(
        SimpleNamespace(xdata=-1, ydata=-0.5),
        SimpleNamespace(xdata=0, ydata=0.5),
    )


def test_failed_first_image(monkeypatch, capsys):
    """A failed initial image leaves nothing to select."""
    monkeypatch.setattr(zoom, "compute_rgba", failed_image)
    viewer = zoom.ZoomViewer()
    try:
        wait([viewer.pending[0]])
        viewer.check_result()
        assert "failed" in viewer.ax.get_title()
        assert "RuntimeError: image computation failed" in capsys.readouterr().err
        select(viewer)
        assert viewer.pending is None
        assert viewer.picture is None
        assert not viewer.history
    finally:
        viewer.executor.shutdown()
        plt.close(viewer.fig)


def test_failed_zoom(monkeypatch):
    """A failed zoom keeps the image and the way back to the first view."""
    monkeypatch.setattr(zoom, "N_COLS", 50)
    monkeypatch.setattr(zoom, "N_ROWS", 48)
    viewer = zoom.ZoomViewer()
    try:
        viewer.pending[0].result()
        viewer.check_result()
        first = viewer.rgba
        select(viewer)
        viewer.pending[0].result()
        viewer.check_result()
        previous = viewer.rgba
        monkeypatch.setattr(zoom, "compute_rgba", failed_image)
        select(viewer)
        # keys are ignored while an image is computed
        viewer.on_key(SimpleNamespace(key="b"))
        wait([viewer.pending[0]])
        viewer.check_result()
        assert "failed" in viewer.ax.get_title()
        assert viewer.pending is None
        assert viewer.rgba is previous
        assert len(viewer.history) == 1
        viewer.on_key(SimpleNamespace(key="b"))
        assert viewer.rgba is first
    finally:
        viewer.executor.shutdown()
        plt.close(viewer.fig)


def test_reset_and_back(monkeypatch):
    monkeypatch.setattr(zoom, "N_COLS", 50)
    monkeypatch.setattr(zoom, "N_ROWS", 48)
    viewer = zoom.ZoomViewer()
    reset = SimpleNamespace(key="0")
    back = SimpleNamespace(key="b")
    try:
        viewer.pending[0].result()
        viewer.check_result()
        first = viewer.rgba
        select(viewer)
        viewer.on_key(reset)
        assert not viewer.history
        viewer.pending[0].result()
        viewer.check_result()
        detail = viewer.rgba
        assert len(viewer.history) == 1
        viewer.on_key(reset)
        assert viewer.rgba is first
        assert viewer.window == zoom.START_WINDOW
        assert viewer.max_iter == zoom.START_MAX_ITER
        viewer.on_key(reset)
        viewer.on_key(back)
        assert viewer.rgba is detail
        viewer.on_key(back)
        assert viewer.rgba is first
    finally:
        viewer.executor.shutdown()
        plt.close(viewer.fig)


def test_options_change_colors(monkeypatch):
    """--cmap and --smooth reach the computation; a bad colormap is an error."""
    window = (-0.8, -0.7, 0.05, 0.15)
    monkeypatch.setattr(zoom, "N_COLS", 20)
    monkeypatch.setattr(zoom, "N_ROWS", 20)
    banded = zoom.compute_rgba(window, 50)[0]
    monkeypatch.setattr(zoom, "CMAP", "viridis")
    assert not (zoom.compute_rgba(window, 50)[0] == banded).all()
    monkeypatch.setattr(zoom, "CMAP", "magma")
    monkeypatch.setattr(zoom, "SMOOTH", True)
    assert not (zoom.compute_rgba(window, 50)[0] == banded).all()
    assert zoom.parse_args(["--cmap", "viridis", "--smooth"]).smooth
    with pytest.raises(SystemExit):
        zoom.parse_args(["--cmap", "nope"])
