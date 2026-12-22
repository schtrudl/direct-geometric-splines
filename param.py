#!/usr/bin/env python3

import numpy as np


def param(
    P: np.ndarray[tuple[int, int], np.float64],
    n: list[int],
    alfa: float = 1,
    lambdas: list[float] | None = None,
) -> list[float]:
    N = P.shape[0] - 1
    m = len(n)
    assert sum(n) - (m - 1) == N
    u = [0.0]
    for j in range(1, m + 1):
        s = sum(n[: j - 1]) - (j - 1)
        e = s + n[j - 1]
        p = P[s : e + 1, :].copy()
        if lambdas is not None:
            lambda1 = lambdas[j - 1]
            lambda2 = lambdas[j]
            prva = (1 - lambda1) * p[0, :] + lambda1 * p[1, :]
            zadna = (1 - lambda2) * p[-2, :] + lambda2 * p[-1, :]
            p[0, :] = prva
            p[-1, :] = zadna

        d = sum(
            np.linalg.norm(p[i + 1, :] - p[i, :]) ** alfa for i in range(p.shape[0] - 1)
        )
        u.append(u[-1] + d)
    return u


if __name__ == "__main__":
    import unittest

    class TestParam(unittest.TestCase):
        def test_basic(self):
            P = np.array([[0.0, 0.0], [4.0, 3.0]])
            self.assertEqual(param(P, [1]), [0.0, 5.0])
            P = np.array([[0.0, 0.0], [4.0, 3.0]])
            self.assertEqual(param(P, [1, 1], lambdas=[0.0, 0.5, 1.0]), [0.0, 2.5, 5.0])
            self.assertEqual(P.tolist(), [[0.0, 0.0], [4.0, 3.0]])
            P = np.array([[0.0, 0.0], [4.0, 3.0], [8.0, 6.0]])
            self.assertEqual(param(P, [2]), [0.0, 10.0])
            P = np.array([[0.0, 0.0], [4.0, 3.0], [8.0, 6.0], [0.0, 0.0]])
            self.assertEqual(param(P, [2, 2]), [0.0, 10.0, 25.0])

    unittest.main()
