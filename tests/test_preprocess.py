"""Tests for preprocessing: gap filling, registration, NDSI and period averaging."""

import dataclasses

import numpy as np
import pytest

from glaciers.config import PreprocessConfig
from glaciers.download import Scene
from glaciers.preprocess import average_periods, fill_missing, ndsi, preprocess, register

CFG = PreprocessConfig(
    roi=(0, 128, 0, 128),
    period_months=3,
    ndsi_threshold=0.3,
    registration="ecc",
    ecc_max_iter=2000,
    ecc_eps=1e-6,
)


def _smooth(shape: tuple[int, int], shift: int = 0) -> np.ndarray:
    """Builds a smooth test image from Gaussian blobs, shifted to the right by ``shift`` px."""
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    img = np.zeros(shape, dtype=np.float32)
    for r, c, s in [(40, 40, 12), (80, 90, 15), (60, 60, 20), (100, 30, 10)]:
        img += np.exp(-((rows - r) ** 2 + (cols - c - shift) ** 2) / (2 * s**2))
    return img


def _scene(img: np.ndarray, day: str) -> Scene:
    """Builds a 7-band scene whose green (2) and swir16 (5) bands carry ``img``."""
    bands = np.zeros((7, *img.shape), dtype=np.float32)
    bands[2] = img
    bands[5] = img
    return Scene(np.datetime64(day), bands)


def test_fill_missing_no_nan() -> None:
    """Holes are filled and known pixels stay unchanged."""
    img = _smooth((20, 20))
    holed = img.copy()
    holed[8:11, 8:11] = np.nan
    out = fill_missing(holed)
    assert not np.isnan(out).any()
    known = ~np.isnan(holed)
    np.testing.assert_array_equal(out[known], img[known])


def test_ndsi_values() -> None:
    """NDSI follows (green - swir) / (green + swir), values below the threshold become 0."""
    out = ndsi(np.array([0.5, 0.2]), np.array([0.1, 0.2]), threshold=0.3)
    np.testing.assert_allclose(out, [0.667, 0.0], atol=1e-3)


def test_ndsi_zero_denominator() -> None:
    """Green and swir both 0 give 0, never NaN or inf."""
    out = ndsi(np.array([0.0]), np.array([0.0]), threshold=0.3)
    assert np.isfinite(out).all()
    assert out[0] == 0.0


def test_average_periods_keeps_dates() -> None:
    """Each period is the mean of exactly the scenes dated inside it."""
    months = list(range(1, 13))
    rng = np.random.default_rng(0)
    rng.shuffle(months)
    scenes = [
        Scene(np.datetime64(f"2014-{m:02d}-15"), np.full((1, 2, 2), m, dtype=np.float32))
        for m in months
    ]
    out, report = average_periods(scenes, months=3, years=[2014])
    assert [str(s.date) for s in out] == ["2014-01-01", "2014-04-01", "2014-07-01", "2014-10-01"]
    assert [float(s.bands.mean()) for s in out] == [2.0, 5.0, 8.0, 11.0]
    assert report.interpolated == [] and report.dropped == []


def test_average_periods_edges() -> None:
    """Empty edge periods are dropped, empty inner periods are interpolated."""
    months_2013 = [4, 5, 6, 7, 8, 9, 10, 11, 12]
    months_2014 = [1, 2, 3, 7, 8, 9, 10, 11, 12]
    scenes = [
        Scene(np.datetime64(f"{y}-{m:02d}-15"), np.full((1, 2, 2), m, dtype=np.float32))
        for y, ms in [(2013, months_2013), (2014, months_2014)]
        for m in ms
    ]
    out, report = average_periods(scenes, months=3, years=[2013, 2014])
    assert report.dropped == ["2013-01"]
    assert report.interpolated == ["2014-04"]
    dates = [str(s.date) for s in out]
    assert dates[0] == "2013-04-01" and len(dates) == 7
    q2 = out[dates.index("2014-04-01")].bands.mean()
    assert q2 == (2.0 + 8.0) / 2


def test_register_recovers_shift() -> None:
    """Two shifted copies of an image are aligned to each other."""
    base, shifted = _smooth((128, 128)), _smooth((128, 128), shift=3)
    scenes = [_scene(base, "2014-01-01"), _scene(shifted, "2014-02-01")]
    before = np.abs(base - shifted)[20:108, 20:108].max()
    out, skipped = register(scenes, template_idx=[0, 1], cfg=CFG)
    after = np.abs(out[0].bands[0] - out[1].bands[0])[20:108, 20:108].max()
    assert skipped == []
    assert before > 0.1
    assert after < 0.1 * before


def test_register_skips_failed_scene() -> None:
    """A scene ECC cannot align is reported and left out."""
    img = _smooth((128, 128))
    blank = np.zeros_like(img)
    scenes = [
        _scene(img, "2014-01-01"),
        _scene(blank, "2014-02-01"),
        _scene(img, "2014-03-01"),
    ]
    out, skipped = register(scenes, template_idx=[0, 2], cfg=CFG)
    assert skipped == [np.datetime64("2014-02-01")]
    assert [str(s.date) for s in out] == ["2014-01-01", "2014-03-01"]


def test_template_only_from_given_indices() -> None:
    """Scenes outside ``template_idx`` do not influence the registration of the others."""
    base, shifted = _smooth((128, 128)), _smooth((128, 128), shift=3)
    other_a, other_b = _smooth((128, 128), shift=6), _smooth((128, 128), shift=-6)
    run_a, _ = register(
        [_scene(base, "2014-01-01"), _scene(shifted, "2014-02-01"), _scene(other_a, "2014-03-01")],
        template_idx=[0, 1],
        cfg=CFG,
    )
    run_b, _ = register(
        [_scene(base, "2014-01-01"), _scene(shifted, "2014-02-01"), _scene(other_b, "2014-03-01")],
        template_idx=[0, 1],
        cfg=CFG,
    )
    for a, b in zip(run_a[:2], run_b[:2], strict=True):
        np.testing.assert_array_equal(a.bands, b.bands)


def test_ndsi_bounded_with_negative_reflectance() -> None:
    """Slightly negative reflectance (dark shadow) cannot push NDSI outside [-1, 1]."""
    green = np.array([-0.1, 0.0101, 0.5, -0.05])
    swir = np.array([0.05, -0.01, -0.02, -0.04])
    out = ndsi(green, swir, threshold=0.3)
    assert np.isfinite(out).all()
    assert (out >= 0).all() and (out <= 1).all()


def test_preprocess_without_registration_keeps_pixels() -> None:
    """With registration "none", each period is the NDSI of its scenes, pixel for pixel."""
    rng = np.random.default_rng(0)
    scenes = []
    for month in (1, 4, 7, 10):
        bands = np.full((7, 128, 128), 0.1, dtype=np.float32)
        bands[2] = 0.4 + 0.5 * rng.random((128, 128), dtype=np.float32)
        scenes.append(Scene(np.datetime64(f"2014-{month:02d}-15"), bands))
    cfg = dataclasses.replace(CFG, registration="none")
    stack, dates, report = preprocess(scenes, cfg, years=[2014])
    assert report.skipped == []
    for scene, image in zip(scenes, stack, strict=True):
        np.testing.assert_allclose(image, ndsi(scene.bands[2], scene.bands[5], 0.3), rtol=1e-6)


def test_preprocess_without_registration_keeps_blank_scene() -> None:
    """Without registration nothing is skipped, even a scene ECC could not align."""
    img = _smooth((128, 128))
    scenes = [_scene(img, "2014-01-15"), _scene(np.zeros_like(img), "2014-04-15")]
    cfg = dataclasses.replace(CFG, registration="none")
    stack, _, report = preprocess(scenes, cfg, years=[2014])
    assert report.skipped == []
    assert len(stack) == 2


def test_unknown_registration_raises() -> None:
    """A registration name other than none or ecc is an error."""
    cfg = dataclasses.replace(CFG, registration="homography")
    with pytest.raises(ValueError, match="registration"):
        preprocess([_scene(_smooth((128, 128)), "2014-01-15")], cfg, years=[2014])
