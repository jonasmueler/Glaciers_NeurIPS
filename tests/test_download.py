"""Tests for the download helpers that do not need the network."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pystac

from glaciers.download import (
    Scene,
    choose_epsg,
    read_scenes,
    save_scenes,
    to_reflectance,
    too_many_missing,
)


def _item(epsg: int) -> pystac.Item:
    """Builds a minimal STAC item with a projection code."""
    return pystac.Item(
        id=f"item-{epsg}",
        geometry=None,
        bbox=None,
        datetime=datetime(2014, 1, 1),
        properties={"proj:epsg": epsg},
    )


def test_to_reflectance() -> None:
    """Collection-2 digital numbers map to surface reflectance."""
    out = to_reflectance(np.array([0, 10000, 43636]))
    np.testing.assert_allclose(out, [-0.2, 0.075, 1.0], atol=1e-4)


def test_choose_epsg() -> None:
    """The most common projection wins."""
    items = [_item(32643), _item(32643), _item(32644)]
    assert choose_epsg(items) == 32643


def test_choose_epsg_reads_proj_code() -> None:
    """Items that carry the newer ``proj:code`` property are read as well."""
    items = [_item(32643), _item(32644), _item(32644)]
    for item in items:
        epsg = item.properties.pop("proj:epsg")
        item.properties["proj:code"] = f"EPSG:{epsg}"
    assert choose_epsg(items) == 32644


def test_missing_filter() -> None:
    """A scene with too many missing pixels in any band is dropped."""
    bands = np.ones((7, 10, 10), dtype=np.float32)
    bands[2].flat[:60] = np.nan
    assert too_many_missing(bands, max_missing=0.5)
    bands = np.ones((7, 10, 10), dtype=np.float32)
    bands[2].flat[:40] = np.nan
    assert not too_many_missing(bands, max_missing=0.5)


def test_save_read_roundtrip(tmp_path: Path) -> None:
    """Scenes come back sorted by date with unchanged arrays."""
    rng = np.random.default_rng(0)
    late = Scene(np.datetime64("2015-06-01"), rng.random((7, 4, 5), dtype=np.float32))
    early = Scene(np.datetime64("2014-03-01"), rng.random((7, 4, 5), dtype=np.float32))
    save_scenes([late, early], tmp_path)
    back = read_scenes(tmp_path)
    assert [s.date for s in back] == [early.date, late.date]
    np.testing.assert_array_equal(back[0].bands, early.bands)
    np.testing.assert_array_equal(back[1].bands, late.bands)
