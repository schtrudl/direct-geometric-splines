#!/usr/bin/env python3

import numpy as np

from ext_bernstein import ext_bernstein


def segment_curve(
    P: np.ndarray[tuple[int, int], np.float64],
    lambda1: float,
    lambda2: float,
    t: np.ndarray[tuple[int], np.float64],
) -> np.ndarray[tuple[int, int], np.float64]:
    n = P.shape[0] - 1
    return sum(P[k] * ext_bernstein(n, k, lambda1, lambda2, t) for k in range(n + 1))


def curve(
    P: np.ndarray[tuple[int, int], np.float64],
    n: list[int],
    u: list[float],
    lambdas: list[float],
    us: np.ndarray[tuple[int], np.float64],
) -> np.ndarray[tuple[int, int], np.float64]:
    N = P.shape[0] - 1
    m = len(n)
    assert len(u) == m + 1
    assert sum(n) - (m - 1) == N
    assert len(lambdas) == m + 1
    result = np.zeros((us.shape[0], P.shape[1]), dtype=np.float64)
    for j in range(1, m + 1):
        s = sum(n[: j - 1]) - (j - 1)
        e = s + n[j - 1]
        p = P[s:e, :]
        lambda1 = lambdas[j - 1]
        lambda2 = lambdas[j]
        if n[j - 1] == 1:
            assert lambda1 < lambda2
        mask = u[j - 1] <= us <= u[j]
        t = (us[mask] - u[j - 1]) / (u[j] - u[j - 1])
        result[mask, :] = segment_curve(p, lambda1, lambda2, t)
    return result
