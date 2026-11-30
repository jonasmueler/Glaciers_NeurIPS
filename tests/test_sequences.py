"""Tests for patch extraction and the sequence index."""

import numpy as np

from glaciers.sequences import extract_patches, reassemble, sequence_index


def test_patch_roundtrip_non_square() -> None:
    """Patches of a non-square image reassemble to the image; stride runs along columns first."""
    img = np.random.default_rng(0).random((120, 90)).astype(np.float32)
    patches = extract_patches(img, size=50, stride=10)
    np.testing.assert_array_equal(patches[1], img[0:50, 10:60])
    back = reassemble(patches, img.shape, size=50, stride=10)
    np.testing.assert_allclose(back, img, rtol=1e-6)


def test_sequence_index_count() -> None:
    """36 scenes of 800 x 800 px give 29 time windows at 76 x 76 locations."""
    index = sequence_index(36, (800, 800), size=50, stride=10, window=4)
    assert index.shape == (29 * 76 * 76, 3)
    assert index[:, 0].max() == 28
    assert index[:, 1].max() == 750 and index[:, 2].max() == 750
