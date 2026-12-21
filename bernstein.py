#!/usr/bin/env python3

from math import comb

import numpy as np


def bernstein(
    n: int, i: int, t: np.ndarray[tuple[int, int], np.float64]
) -> np.ndarray[tuple[int, int], np.float64]:
    if i < 0 or i > n:
        return np.zeros_like(t)
    return comb(n, i) * (t**i) * ((1 - t) ** (n - i))


if __name__ == "__main__":
    import unittest

    class TestBernstein(unittest.TestCase):
        def test_basic(self):
            t = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            np.testing.assert_allclose(
                bernstein(1, 0, t), np.array([1.0, 0.5, 0.0], dtype=np.float64)
            )
            np.testing.assert_allclose(
                bernstein(1, 1, t), np.array([0.0, 0.5, 1.0], dtype=np.float64)
            )

        def test_basic_2d(self):
            t = np.array([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]], dtype=np.float64)
            np.testing.assert_allclose(
                bernstein(1, 0, t),
                np.array([[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]], dtype=np.float64),
            )
            np.testing.assert_allclose(
                bernstein(1, 1, t),
                np.array([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]], dtype=np.float64),
            )

        def test_oob(self):
            t = np.array([-0.5, 0.0, 0.5, 1.0, 1.5], dtype=np.float64)
            np.testing.assert_allclose(
                bernstein(1, -1, t),
                np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            )
            np.testing.assert_allclose(
                bernstein(1, 2, t),
                np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            )

        def test_oob_2d(self):
            t = np.array(
                [[-0.5, 0.0, 0.5, 1.0, 1.5], [1.5, 1.0, 0.5, 0.0, -0.5]],
                dtype=np.float64,
            )
            np.testing.assert_allclose(
                bernstein(1, -1, t),
                np.zeros_like(t),
            )
            np.testing.assert_allclose(
                bernstein(1, 2, t),
                np.zeros_like(t),
            )

    unittest.main()
