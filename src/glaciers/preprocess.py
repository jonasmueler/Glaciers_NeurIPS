"""Preprocessing of downloaded scenes into a stack of NDSI images.

Order: crop to the region of interest, fill missing pixels, register all scenes
to a common template with ECC, compute the NDSI, and average over fixed
periods. Every step keeps each scene's date attached, so an image can never be
paired with the wrong date.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from glaciers.config import PreprocessConfig
from glaciers.download import Scene

logger = logging.getLogger(__name__)

GREEN_IDX = 2
"""Position of the green band in the configured band order."""
SWIR16_IDX = 5
"""Position of the swir16 band in the configured band order."""

# Weights of the gap-filling kernel (Vonica, Ancuta and Frincu, 2021).
VONICA_KERNEL = np.array(
    [
        [1, 2, 3, 2, 1],
        [2, 4, 6, 4, 2],
        [3, 6, 9, 6, 3],
        [2, 4, 6, 4, 2],
        [1, 2, 3, 2, 1],
    ],
    dtype=np.float64,
)


@dataclass
class PeriodReport:
    """What happened while averaging scenes over periods.

    Attributes:
        n_per_period: Number of scenes per period, keyed by the period start ``YYYY-MM``.
        interpolated: Inner periods without scenes, filled by linear interpolation.
        dropped: Periods without scenes at the start or end, left out.
        skipped: Dates of scenes left out because registration failed.
    """

    n_per_period: dict[str, int] = field(default_factory=dict)
    interpolated: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def fill_missing(img: np.ndarray) -> np.ndarray:
    """Fills NaN pixels with a weighted mean of their known 5 x 5 neighbours.

    The step repeats until no NaN is left, so larger holes fill from the edge
    inwards.

    Args:
        img: 2-D image with NaN for missing pixels.

    Returns:
        The image without NaN; known pixels are unchanged.

    Raises:
        ValueError: If the image has no known pixel at all.
    """
    out = np.array(img, dtype=np.float64)
    if np.isnan(out).all():
        raise ValueError("Image has no known pixel to fill from")
    while np.isnan(out).any():
        known = (~np.isnan(out)).astype(np.float64)
        values = np.nan_to_num(out)
        num = cv2.filter2D(values * known, -1, VONICA_KERNEL, borderType=cv2.BORDER_CONSTANT)
        den = cv2.filter2D(known, -1, VONICA_KERNEL, borderType=cv2.BORDER_CONSTANT)
        fillable = np.isnan(out) & (den > 0)
        out[fillable] = num[fillable] / den[fillable]
    return out.astype(np.asarray(img).dtype)


def crop(scene: Scene, roi: tuple[int, int, int, int]) -> Scene:
    """Crops a scene to a pixel region.

    Args:
        scene: Scene of shape (C, H, W).
        roi: (row start, row end, column start, column end).

    Returns:
        The cropped scene with the same date.
    """
    r0, r1, c0, c1 = roi
    return Scene(scene.date, scene.bands[:, r0:r1, c0:c1].copy())


def _ecc_image(scene: Scene) -> np.ndarray:
    """Builds the 3-channel (green, swir16, swir16) image that ECC registers.

    Args:
        scene: Scene with all configured bands.

    Returns:
        Image of shape (H, W, 3), float32.
    """
    b = scene.bands
    return np.stack([b[GREEN_IDX], b[SWIR16_IDX], b[SWIR16_IDX]], axis=2).astype(np.float32)


def _gray(img: np.ndarray) -> np.ndarray:
    """Converts a 3-channel image to grey the way the 2023 code did (OpenCV BGR weights).

    Args:
        img: Image of shape (H, W, 3).

    Returns:
        Grey image of shape (H, W), float32.
    """
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def register(
    scenes: Sequence[Scene], template_idx: Sequence[int], cfg: PreprocessConfig
) -> tuple[list[Scene], list[np.datetime64]]:
    """Registers scenes to a template with ECC and a homography.

    The template is the median-filtered mean of the scenes in ``template_idx``.
    As in 2023, each scene starts from the warp found for the previous one.

    Args:
        scenes: Scenes with all configured bands, in date order.
        template_idx: Positions of the scenes that form the template.
        cfg: Preprocessing settings (ECC iterations and threshold).

    Returns:
        The registered scenes with the two channels (green, swir16), and the
        dates of scenes that ECC could not align.

    Raises:
        ValueError: If ``template_idx`` is empty.
    """
    if len(template_idx) == 0:
        raise ValueError("template_idx must name at least one scene")
    images = [_ecc_image(s) for s in scenes]
    template = np.mean([images[i] for i in template_idx], axis=0).astype(np.float32)
    template = np.stack([cv2.medianBlur(template[:, :, c], 3) for c in range(3)], axis=2)
    gray_template = _gray(template)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_max_iter, cfg.ecc_eps)
    warp = np.eye(3, dtype=np.float32)
    registered: list[Scene] = []
    skipped: list[np.datetime64] = []
    for scene, img in zip(scenes, images, strict=True):
        try:
            _, new_warp = cv2.findTransformECC(
                gray_template, _gray(img), warp.copy(), cv2.MOTION_HOMOGRAPHY, criteria, None, 1
            )
        except cv2.error:
            logger.warning("%s skipped: ECC did not converge", scene.date)
            skipped.append(scene.date)
            continue
        warp = new_warp
        height, width = img.shape[:2]
        out = cv2.warpPerspective(
            img, warp, (width, height), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        )
        registered.append(Scene(scene.date, np.transpose(out[:, :, :2], (2, 0, 1)).copy()))
    return registered, skipped


def ndsi(green: np.ndarray, swir: np.ndarray, threshold: float) -> np.ndarray:
    """Computes the Normalized Difference Snow Index and zeroes values below a threshold.

    Args:
        green: Green reflectance.
        swir: Short-wave infrared (swir16) reflectance.
        threshold: NDSI values below this are set to 0.

    Returns:
        NDSI as float32 in [0, 1] after thresholding; reflectance is clipped at 0
        first, and the index is 0 where green + swir is 0 or below ``threshold``.
    """
    # Surface reflectance can be slightly negative in dark shadow; clipped at 0 the
    # index stays within [-1, 1].
    green = np.clip(np.asarray(green, dtype=np.float64), 0.0, None)
    swir = np.clip(np.asarray(swir, dtype=np.float64), 0.0, None)
    den = green + swir
    out = np.divide(green - swir, den, out=np.zeros_like(den), where=den != 0)
    out[out < threshold] = 0.0
    return out.astype(np.float32)


def period_starts(years: Sequence[int], months: int) -> list[np.datetime64]:
    """Lists the start dates of all averaging periods.

    Args:
        years: Years, in order.
        months: Period length in months; must divide 12.

    Returns:
        Start dates, e.g. 2014-01-01, 2014-04-01, ... for ``months=3``.

    Raises:
        ValueError: If ``months`` does not divide 12.
    """
    if 12 % months != 0:
        raise ValueError(f"period length {months} does not divide 12")
    return [
        np.datetime64(f"{year}-{month:02d}-01", "D")
        for year in years
        for month in range(1, 13, months)
    ]


def average_periods(
    scenes: Sequence[Scene], months: int, years: Sequence[int]
) -> tuple[list[Scene], PeriodReport]:
    """Averages scenes over fixed periods of ``months`` months.

    Inner periods without scenes are filled by linear interpolation between the
    nearest filled periods; empty periods at the start or end are dropped.

    Args:
        scenes: Scenes in any order.
        months: Period length in months.
        years: Years that the periods cover.

    Returns:
        One scene per kept period, dated with the period start, and a report.
    """
    starts = period_starts(years, months)
    ends = starts[1:] + [np.datetime64(f"{years[-1] + 1}-01-01", "D")]
    report = PeriodReport()
    means: list[np.ndarray | None] = []
    for start, end in zip(starts, ends, strict=True):
        members = [s.bands for s in scenes if start <= s.date.astype("datetime64[D]") < end]
        report.n_per_period[str(start)[:7]] = len(members)
        means.append(np.mean(members, axis=0).astype(np.float32) if members else None)
    filled = [i for i, m in enumerate(means) if m is not None]
    if not filled:
        return [], report
    first, last = filled[0], filled[-1]
    out: list[Scene] = []
    for i, (start, mean) in enumerate(zip(starts, means, strict=True)):
        label = str(start)[:7]
        if i < first or i > last:
            report.dropped.append(label)
            continue
        if mean is None:
            lo = max(j for j in filled if j < i)
            hi = min(j for j in filled if j > i)
            w = (i - lo) / (hi - lo)
            mean = ((1 - w) * means[lo] + w * means[hi]).astype(np.float32)
            report.interpolated.append(label)
        out.append(Scene(start, mean))
    return out, report


def preprocess(
    scenes: Sequence[Scene],
    cfg: PreprocessConfig,
    years: Sequence[int],
    template_idx: Sequence[int] | None = None,
) -> tuple[np.ndarray, list[np.datetime64], PeriodReport]:
    """Runs the whole preprocessing chain.

    Args:
        scenes: Downloaded scenes in date order.
        cfg: Preprocessing settings.
        years: Years that the averaging periods cover.
        template_idx: Positions of the scenes that form the registration
            template; all scenes if None. Ignored without registration.

    Returns:
        The NDSI stack of shape (T, H, W), float32, the period start dates, and a report.

    Raises:
        ValueError: If ``cfg.registration`` is neither ``none`` nor ``ecc``.
    """
    if cfg.registration not in ("none", "ecc"):
        raise ValueError(f"unknown registration {cfg.registration!r}; use none or ecc")
    cropped = [crop(s, cfg.roi) for s in scenes]
    filled = [Scene(s.date, np.stack([fill_missing(band) for band in s.bands])) for s in cropped]
    if cfg.registration == "ecc":
        idx = list(range(len(filled))) if template_idx is None else list(template_idx)
        registered, skipped = register(filled, idx, cfg)
    else:
        registered = [Scene(s.date, s.bands[[GREEN_IDX, SWIR16_IDX]]) for s in filled]
        skipped = []
    snow = [
        Scene(s.date, ndsi(s.bands[0], s.bands[1], cfg.ndsi_threshold)[None]) for s in registered
    ]
    averaged, report = average_periods(snow, cfg.period_months, years)
    report.skipped = [str(d) for d in skipped]
    stack = np.stack([s.bands[0] for s in averaged]).astype(np.float32)
    return stack, [s.date for s in averaged], report
