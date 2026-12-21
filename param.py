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
    if lambdas is None:
        lambdas = [0.0] + [0.5] * (m - 1) + [1.0]
    assert len(lambdas) == m + 1
    for j in range(1, m + 1):
        lambda1 = lambdas[j - 1]
        lambda2 = lambdas[j]
        if n[j - 1] == 1:
            assert lambda1 < lambda2
        s = sum(n[: j - 1]) - (j - 1)
        sP = (1 - lambda1) * P[s, :] + lambda1 * P[s + 1, :]
        e = s + n[j - 1]
        eP = (1 - lambda2) * P[e - 1, :] + lambda2 * P[e, :]
        u.append(u[-1] + np.linalg.norm(eP - sP) ** alfa)
    return u


if __name__ == "__main__":
    import unittest

    class TestParam(unittest.TestCase):
        def test_basic(self):
            P = np.array([[0.0, 0.0], [4.0, 3.0]])
            self.assertEqual(param(P, [1]), [0.0, 5.0])
            P = np.array([[0.0, 0.0], [4.0, 3.0]])
            self.assertEqual(param(P, [1, 1]), [0.0, 2.5, 5.0])
            P = np.array([[0.0, 0.0], [4.0, 3.0], [8.0, 6.0]])
            self.assertEqual(param(P, [2]), [0.0, 10.0])
            P = np.array([[0.0, 0.0], [4.0, 3.0], [8.0, 6.0], [0.0, 0.0]])
            self.assertEqual(param(P, [2, 2]), [0.0, 7.5, 15.0])

    unittest.main()
