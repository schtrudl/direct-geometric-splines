#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt

from ext_bernstein import ext_bernstein


def segment_curve(
    P: np.ndarray[tuple[int, int], np.float64],
    lambda1: float,
    lambda2: float,
    t: np.ndarray[tuple[int], np.float64],
) -> np.ndarray[tuple[int, int], np.float64]:
    n = P.shape[0] - 1
    return sum(
        P[k, :] * ext_bernstein(n, k, t, lambda1, lambda2)[:, None]
        for k in range(n + 1)
    )


def plot_segment(
    ax: plt.Axes,
    P: np.ndarray[tuple[int, int], np.float64],
    lambda1: float,
    lambda2: float,
    u1: float,
    u2: float,
    density: int = 100,
    **kwargs,
) -> list[plt.Line2D]:
    t = np.linspace(0.0, 1.0, max(2, int((u2 - u1) * density) + 1))
    pts = segment_curve(P, lambda1, lambda2, t)
    return ax.plot(pts[:, 0], pts[:, 1], **kwargs)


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
        p = P[s : e + 1, :]
        lambda1 = lambdas[j - 1]
        lambda2 = lambdas[j]
        if n[j - 1] == 1:
            assert lambda1 < lambda2
        mask = (u[j - 1] <= us) & (us <= u[j])
        t = (us[mask] - u[j - 1]) / (u[j] - u[j - 1])
        result[mask, :] = segment_curve(p, lambda1, lambda2, t)
    return result


def plot_curve(
    ax: plt.Axes,
    P: np.ndarray[tuple[int, int], np.float64],
    n: list[int],
    u: list[float],
    lambdas: list[float],
    density: int = 100,
    **kwargs,
) -> list[list[plt.Line2D]]:
    lines: list[list[plt.Line2D]] = []
    m = len(n)
    for j in range(1, m + 1):
        s = sum(n[: j - 1]) - (j - 1)
        e = s + n[j - 1]
        p = P[s : e + 1, :]
        lambda1 = lambdas[j - 1]
        lambda2 = lambdas[j]
        lines.append(
            plot_segment(
                ax,
                p,
                lambda1,
                lambda2,
                u[j - 1],
                u[j],
                density=density,
                **kwargs,
            )
        )
    return lines


def design2math(
    control_points: list[list[float]], edge_ratios: list[list[float]], closed: bool
) -> tuple[np.ndarray[tuple[int, int], np.float64], list[int], list[float]]:
    """
    Convert design control points and edge ratios into mathematical representation suitable for curve computation.
    """
    n_lambdas = sum(len(ratios) for ratios in edge_ratios)
    N = len(control_points)
    if n_lambdas == 0 or (not closed and n_lambdas < 2) or N < 2:
        return None
    if closed:
        assert len(edge_ratios) == len(control_points)
    else:
        assert len(edge_ratios) == len(control_points) - 1
    P = np.array(control_points, dtype=np.float64)
    last_lambda = None
    n: list[int] = []
    lambdas: list[float] = []
    for vi, ratios in enumerate(edge_ratios):
        for li, lambda_ in enumerate(ratios):
            if last_lambda is not None:  # we are not first
                if last_lambda[0] == vi:
                    assert lambdas[-1] < lambda_
                n.append(vi - last_lambda[0] + 1)
            last_lambda = (vi, li)
            lambdas.append(lambda_)
    if closed:
        P = np.vstack([P, P[:2, :]])
        for vi, ratios in enumerate(edge_ratios):
            for li, lambda_ in enumerate(ratios):
                n.append(N - (last_lambda[0] - vi) + 1)
                lambdas.append(lambda_)
                return (P, n, lambdas)

    return (P, n, lambdas)


if __name__ == "__main__":
    import unittest

    class DesignToMathTests(unittest.TestCase):
        def test_empty(self):
            self.assertIsNone(design2math([[0, 0], [1, 0]], [], False))
            self.assertIsNone(design2math([[0, 0], [1, 0]], [], True))
            self.assertIsNone(design2math([[0, 0], [1, 0]], [[0.5]], False))

        def test_num_arguments(self):
            self.assertRaisesRegex(
                AssertionError,
                ".*",
                design2math,
                [[0, 0], [1, 0]],
                [[0.5], [0.7]],
                False,
            )
            self.assertRaisesRegex(
                AssertionError, ".*", design2math, [[0, 0], [1, 0]], [[0.5]], True
            )

        def test_line(self):
            control_points = [[0.0, 0.0], [1.0, 0.0]]
            edge_ratios = [[0.0, 0.5, 1.0]]
            closed = False
            P, n, lambdas = design2math(control_points, edge_ratios, closed)
            self.assertEqual(P.tolist(), [[0.0, 0.0], [1.0, 0.0]])
            self.assertEqual(n, [1, 1])
            self.assertEqual(lambdas, edge_ratios[0])

        def test_open_triangle(self):
            control_points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            edge_ratios = [[0.0], [1.0]]
            closed = False
            P, n, lambdas = design2math(control_points, edge_ratios, closed)
            self.assertEqual(P.tolist(), [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            self.assertEqual(n, [2])
            self.assertEqual(lambdas, [0.0, 1.0])

            edge_ratios = [[0.5], [0.5]]
            P, n, lambdas = design2math(control_points, edge_ratios, closed)
            self.assertEqual(P.tolist(), [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            self.assertEqual(n, [2])
            self.assertEqual(lambdas, [0.5, 0.5])

            edge_ratios = [[0.0, 0.5], [0.5, 1.0]]
            P, n, lambdas = design2math(control_points, edge_ratios, closed)
            self.assertEqual(P.tolist(), [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            self.assertEqual(n, [1, 2, 1])
            self.assertEqual(lambdas, [0.0, 0.5, 0.5, 1.0])

        def test_closed_triangle(self):
            control_points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            edge_ratios = [[0.5], [], []]
            closed = True
            P, n, lambdas = design2math(control_points, edge_ratios, closed)
            self.assertEqual(
                P.tolist(),
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
            )
            self.assertEqual(n, [4])
            self.assertEqual(lambdas, [0.5, 0.5])

            edge_ratios = [[0.5], [0.5], []]
            P, n, lambdas = design2math(control_points, edge_ratios, closed)
            self.assertEqual(
                P.tolist(),
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
            )
            self.assertEqual(n, [2, 3])
            self.assertEqual(lambdas, [0.5, 0.5, 0.5])

            edge_ratios = [[0.5], [0.5], [0.5]]
            P, n, lambdas = design2math(control_points, edge_ratios, closed)
            self.assertEqual(
                P.tolist(),
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
            )
            self.assertEqual(n, [2, 2, 2])
            self.assertEqual(lambdas, [0.5, 0.5, 0.5, 0.5])

    class TestCurve(unittest.TestCase):
        def test_linear_segment_endpoints(self):
            P = np.array([[0.0, 0.0], [1.0, 0.0]])
            lambdas = [0.25, 0.75]
            u = [0.0, 0.5]
            us = np.array(u)
            result = curve(P, [1], u, lambdas, us)
            np.testing.assert_allclose(result, [[0.25, 0.0], [0.75, 0.0]])

    unittest.main()
