"""Shortcut-test perturbations:  python -m pytest tests -q

Regression test for the bug of the JIIM version, where ``center_occluded``
produced exactly the same image as ``border_only``.
"""
import numpy as np
import pytest

from cxrrel.data import frame_mask, perturb

LEVEL = 0.15


def _img(seed=0, size=224):
    return np.random.default_rng(seed).random((size, size)).astype(np.float32)


def _apply(kind, img):
    return perturb(img, kind, LEVEL, np.random.default_rng(0))


def test_frame_mask_geometry():
    m = frame_mask((224, 224), LEVEL)
    b = int(224 * LEVEL)
    assert m[:b].all() and m[-b:].all() and m[:, :b].all() and m[:, -b:].all()
    assert not m[b:-b, b:-b].any()


def test_border_only_keeps_frame_masks_centre():
    img = _img()
    out = _apply("border_only", img)
    m = frame_mask(img.shape, LEVEL)
    np.testing.assert_array_equal(out[m], img[m])
    centre = out[~m]
    assert np.ptp(centre) == 0                                  # constant
    assert centre[0] == pytest.approx(img[m].mean(), abs=1e-6)  # = mean of the visible frame


def test_border_occluded_keeps_centre_masks_frame():
    img = _img()
    out = _apply("border_occluded", img)
    m = frame_mask(img.shape, LEVEL)
    np.testing.assert_array_equal(out[~m], img[~m])
    frame = out[m]
    assert np.ptp(frame) == 0
    assert frame[0] == pytest.approx(img[~m].mean(), abs=1e-6)  # = mean of the visible centre


def test_two_shortcut_tests_are_complementary_not_identical():
    img = _img()
    a, b = _apply("border_only", img), _apply("border_occluded", img)
    assert not np.array_equal(a, b)
    m = frame_mask(img.shape, LEVEL)
    # each one shows exactly the region the other hides
    np.testing.assert_array_equal(np.where(m, a, b), img)


def test_masked_region_does_not_leak():
    """Changing the hidden region must not change the perturbed image."""
    img = _img(0)
    m = frame_mask(img.shape, LEVEL)
    other = img.copy()
    other[~m] = _img(1)[~m]          # different centre
    np.testing.assert_array_equal(_apply("border_only", img), _apply("border_only", other))
    other = img.copy()
    other[m] = _img(2)[m]            # different frame
    np.testing.assert_array_equal(_apply("border_occluded", img), _apply("border_occluded", other))


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        _apply("center_occluded", _img())
