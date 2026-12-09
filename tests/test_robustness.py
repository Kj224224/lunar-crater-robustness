"""Unit tests for Step 4 controlled shift operators."""

import numpy as np
from src.crater_seg.robustness import (
    get_shift_suite,
    shift_directional_shading,
    shift_gain,
    shift_gamma,
    shift_gaussian_noise,
    shift_jpeg,
    shift_resolution,
)


def test_shift_operators_preserve_shape_and_dtype():
    img = np.full((256, 256), 120, dtype=np.uint8)
    img[64:192, 64:192] = 180

    for out in [
        shift_gain(img, 0.5),
        shift_gamma(img, 1.5),
        shift_directional_shading(img, 0.6),
        shift_resolution(img, 4),
        shift_gaussian_noise(img, 10.0, seed=42),
        shift_jpeg(img, 50),
    ]:
        assert out.shape == (256, 256)
        assert out.dtype == np.uint8

    # Deterministic noise check
    n1 = shift_gaussian_noise(img, 10.0, seed=7)
    n2 = shift_gaussian_noise(img, 10.0, seed=7)
    np.testing.assert_array_equal(n1, n2)

    # Suite sanity
    suite = get_shift_suite()
    assert suite[0]["family"] == "clean"
    assert len(suite) >= 15
