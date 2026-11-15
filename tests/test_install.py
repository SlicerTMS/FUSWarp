"""Smoke tests to verify that fuswarp installs and imports correctly."""

import importlib

import pytest


def test_import_fuswarp():
    """Verify the top-level package is importable."""
    import fuswarp

    assert fuswarp is not None


def test_version_string():
    """Verify __version__ is set and looks like a version string."""
    from fuswarp import __version__

    assert isinstance(__version__, str)
    parts = __version__.split(".")
    assert len(parts) >= 2, f"Expected semver-like version, got {__version__}"


def test_warp_importable():
    """Verify that the warp dependency is importable."""
    warp = pytest.importorskip("warp")
    assert warp is not None


def test_modules_importable():
    """Verify that the solver modules import (OpenLIFU and nibabel are optional and imported lazily)."""
    for name in ("fdtd_warp", "geometry", "reciprocity", "optimize", "phantoms", "roi"):
        importlib.import_module(f"fuswarp.{name}")
