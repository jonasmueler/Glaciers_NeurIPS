"""Download of Landsat-8 scenes from the Microsoft Planetary Computer.

Scenes are searched per year with STAC, loaded on one common map grid with
``stackstac``, converted to surface reflectance and stored as one ``.npz`` file
per scene. Every scene keeps its acquisition date.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import planetary_computer
import pystac
import pystac_client
import stackstac

from glaciers.config import DataConfig

logger = logging.getLogger(__name__)

SCALE = 0.0000275
OFFSET = -0.2
NODATA = 0


@dataclass(frozen=True)
class Scene:
    """One satellite scene with its acquisition date.

    Attributes:
        date: Acquisition date.
        bands: Image of shape (C, H, W), float32.
    """

    date: np.datetime64
    bands: np.ndarray


def to_reflectance(dn: np.ndarray) -> np.ndarray:
    """Converts Collection-2 Level-2 digital numbers to surface reflectance.

    Args:
        dn: Digital numbers.

    Returns:
        Surface reflectance as float32.
    """
    return (np.asarray(dn, dtype=np.float32) * SCALE + OFFSET).astype(np.float32)


def item_epsg(item: pystac.Item) -> int:
    """Reads the EPSG code of an item.

    Args:
        item: STAC item with ``proj:epsg`` or the newer ``proj:code`` (``EPSG:<n>``).

    Returns:
        The EPSG code.

    Raises:
        KeyError: If the item has neither property.
    """
    if "proj:epsg" in item.properties:
        return int(item.properties["proj:epsg"])
    return int(str(item.properties["proj:code"]).split(":")[-1])


def choose_epsg(items: Sequence[pystac.Item]) -> int:
    """Picks the most common projection of a set of items.

    Args:
        items: STAC items with a projection property.

    Returns:
        The EPSG code that occurs most often.
    """
    counts = Counter(item_epsg(item) for item in items)
    return counts.most_common(1)[0][0]


def too_many_missing(bands: np.ndarray, max_missing: float) -> bool:
    """Checks whether any band has more missing pixels than allowed.

    Args:
        bands: Image of shape (C, H, W) with NaN for missing pixels.
        max_missing: Largest allowed share of missing pixels, in [0, 1].

    Returns:
        True if the share of NaN pixels in at least one band exceeds ``max_missing``.
    """
    share = np.isnan(bands).reshape(bands.shape[0], -1).mean(axis=1)
    return bool((share > max_missing).any())


def search_items(cfg: DataConfig, year: int) -> list[pystac.Item]:
    """Searches the STAC catalogue for the scenes of one year.

    Args:
        cfg: Download settings.
        year: Year to search.

    Returns:
        Signed STAC items of the platform and below the cloud limit, sorted by date.
    """
    catalog = pystac_client.Client.open(cfg.stac_url, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=[cfg.collection],
        bbox=list(cfg.bbox),
        datetime=f"{year}-01-01/{year}-12-31",
        query={"platform": {"eq": cfg.platform}, "eo:cloud_cover": {"lte": cfg.max_cloud}},
    )
    items = sorted(search.items(), key=lambda item: item.datetime)
    logger.info("%d: %d scenes found", year, len(items))
    return items


def load_scenes(items: Sequence[pystac.Item], cfg: DataConfig) -> list[Scene]:
    """Loads items on one common grid and converts them to reflectance.

    All items are reprojected to the most common projection, so scenes from
    neighbouring UTM zones end up on the same pixel grid.

    Args:
        items: Signed STAC items.
        cfg: Download settings.

    Returns:
        Scenes with bands in the order of ``cfg.bands``, missing pixels as NaN;
        scenes with too many missing pixels are left out.
    """
    if not items:
        return []
    stack = stackstac.stack(
        list(items),
        assets=list(cfg.bands),
        bounds_latlon=tuple(cfg.bbox),
        epsg=choose_epsg(items),
        resolution=cfg.resolution,
        rescale=False,
        dtype="float64",
        fill_value=np.nan,
    )
    scenes = []
    for i in range(stack.shape[0]):
        dn = np.asarray(stack[i].values, dtype=np.float64)
        dn[dn == NODATA] = np.nan
        bands = to_reflectance(dn)
        date = np.datetime64(str(stack.time.values[i])[:10], "D")
        if too_many_missing(bands, cfg.max_missing):
            logger.info("%s dropped: too many missing pixels", date)
            continue
        scenes.append(Scene(date=date, bands=bands))
    return scenes


def save_scenes(scenes: Sequence[Scene], out_dir: Path) -> None:
    """Writes one ``YYYY-MM-DD_<n>.npz`` file per scene.

    Args:
        scenes: Scenes to write.
        out_dir: Output folder, created if needed.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_day: Counter[str] = Counter()
    for scene in scenes:
        day = str(scene.date.astype("datetime64[D]"))
        n = per_day[day]
        per_day[day] += 1
        while (out_dir / f"{day}_{n}.npz").exists():
            n += 1
        np.savez(out_dir / f"{day}_{n}.npz", date=np.array(day), bands=scene.bands)


def read_scenes(in_dir: Path) -> list[Scene]:
    """Reads all scenes of a folder, sorted by date.

    Args:
        in_dir: Folder written by :func:`save_scenes`.

    Returns:
        The scenes in date order.
    """
    scenes = []
    for path in sorted(Path(in_dir).glob("*.npz")):
        with np.load(path) as f:
            scenes.append(Scene(date=np.datetime64(str(f["date"]), "D"), bands=f["bands"]))
    return sorted(scenes, key=lambda s: s.date)


def download(cfg: DataConfig, out_dir: Path) -> int:
    """Downloads all configured years into ``out_dir``.

    Args:
        cfg: Download settings.
        out_dir: Output folder for the scene files.

    Returns:
        Number of scenes written.
    """
    total = 0
    for year in cfg.years:
        scenes = load_scenes(search_items(cfg, year), cfg)
        save_scenes(scenes, out_dir)
        total += len(scenes)
        logger.info("%d: %d scenes kept", year, len(scenes))
    return total
