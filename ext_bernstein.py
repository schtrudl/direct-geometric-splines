#!/usr/bin/env python3

import numpy as np

from bernstein import bernstein


def ext_bernstein(
    n: int,
    i: int,
    t: np.ndarray[tuple[int, int], np.float64],
    lambda1: float,
    lambda2: float,
) -> np.ndarray[tuple[int, int], np.float64]:
    assert 0 <= lambda1 <= 1
    assert 0 <= lambda2 <= 1
    if n == 1:
        assert lambda1 < lambda2
    if i < 0 or i > n:
        return np.zeros_like(t)
    if n == 0:
        return bernstein(n, i, t)
    else:
        return (
            ((1 - lambda1) * bernstein(n, 0, t) if i == 0 else 0.0)
            + (lambda1 * bernstein(n, i - 1, t) if i == 1 else 0.0)
            + (bernstein(n, i, t) if n >= 2 and 1 <= i <= n - 1 else 0.0)
            + ((1 - lambda2) * bernstein(n, i + 1, t) if i == n - 1 else 0.0)
            + (lambda2 * bernstein(n, n, t) if i == n else 0.0)
        )


if __name__ == "__main__":
    import unittest

    class TestBernstein(unittest.TestCase):
        def test_n_1(self):
            """
            Test the extended Bernstein polynomials for n=1 as determined by Example 3.1
            """

            def f10(
                t: np.ndarray[tuple[int], np.float64], lambda1: float, lambda2: float
            ) -> np.ndarray[tuple[int], np.float64]:
                return (1 - lambda1) * (1 - t) + (1 - lambda2) * t

            def f11(
                t: np.ndarray[tuple[int], np.float64], lambda1: float, lambda2: float
            ) -> np.ndarray[tuple[int], np.float64]:
                return lambda1 * (1 - t) + lambda2 * t

            t = np.linspace(0.0, 1.0, 100, dtype=np.float64)
            for lambda1 in [0.0, 0.20, 0.5, 0.70, 1.0]:
                for lambda2 in [0.0, 0.20, 0.5, 0.70, 1.0]:
                    if lambda1 >= lambda2:
                        continue
                    np.testing.assert_allclose(
                        ext_bernstein(1, 0, t, lambda1, lambda2),
                        f10(t, lambda1, lambda2),
                    )
                    np.testing.assert_allclose(
                        ext_bernstein(1, 1, t, lambda1, lambda2),
                        f11(t, lambda1, lambda2),
                    )

        def test_n_2(self):
            """
            Test the extended Bernstein polynomials for n=2 as determined by Example 3.2
            """

            def f20(
                t: np.ndarray[tuple[int], np.float64], lambda1: float, lambda2: float
            ) -> np.ndarray[tuple[int], np.float64]:
                return (1 - lambda1) * ((1 - t) ** 2)

            def f21(
                t: np.ndarray[tuple[int], np.float64], lambda1: float, lambda2: float
            ) -> np.ndarray[tuple[int], np.float64]:
                return (
                    lambda1 * ((1 - t) ** 2) + 2 * t * (1 - t) + (1 - lambda2) * (t**2)
                )

            def f22(
                t: np.ndarray[tuple[int], np.float64], lambda1: float, lambda2: float
            ) -> np.ndarray[tuple[int], np.float64]:
                return lambda2 * (t**2)

            t = np.linspace(0.0, 1.0, 100, dtype=np.float64)
            for lambda1 in [0.0, 0.20, 0.5, 0.70, 1.0]:
                for lambda2 in [0.0, 0.20, 0.5, 0.70, 1.0]:
                    np.testing.assert_allclose(
                        ext_bernstein(2, 0, t, lambda1, lambda2),
                        f20(t, lambda1, lambda2),
                    )
                    np.testing.assert_allclose(
                        ext_bernstein(2, 1, t, lambda1, lambda2),
                        f21(t, lambda1, lambda2),
                    )
                    np.testing.assert_allclose(
                        ext_bernstein(2, 2, t, lambda1, lambda2),
                        f22(t, lambda1, lambda2),
                    )

    unittest.main()
