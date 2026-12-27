#!/usr/bin/env python3

# Authored by GPT-6 Luna

# At each join, Q = (1 - lambda) * D_i + lambda * D_(i+1), with 0 < lambda < 1.
# The adjacent quadratic segments have join derivatives
# 2 * (Q - D_i) = 2 * lambda * (D_(i+1) - D_i) and
# 2 * (D_(i+1) - Q) = 2 * (1 - lambda) * (D_(i+1) - D_i).
# These derivatives point in the same direction, giving G1 continuity; their
# magnitudes can differ, so the join is not necessarily C1.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button

from bernstein import bernstein


def g1_join_points(
    d_points: np.ndarray, join_ratios: np.ndarray | None = None
) -> np.ndarray:
    if d_points.ndim != 2 or d_points.shape[1] != 2:
        raise ValueError("D points must be an N by 2 array")

    join_count = max(0, len(d_points) - 3)
    if join_ratios is None:
        join_ratios = np.full(join_count, 0.5, dtype=np.float64)
    if (
        join_ratios.shape != (join_count,)
        or not np.all(np.isfinite(join_ratios))
        or np.any(join_ratios <= 0)
        or np.any(join_ratios >= 1)
    ):
        raise ValueError("join_ratios must contain one value in (0, 1) per join")

    return np.asarray(
        [
            (1 - ratio) * d_points[i] + ratio * d_points[i + 1]
            for i, ratio in enumerate(join_ratios, start=1)
        ],
        dtype=np.float64,
    ).reshape((-1, 2))


def g1_quadratic_bezier_segments(
    d_points: np.ndarray, join_ratios: np.ndarray | None = None
) -> np.ndarray:
    if d_points.ndim != 2 or d_points.shape[1] != 2:
        raise ValueError("D points must be an N by 2 array")

    segment_count = len(d_points) - 2
    if segment_count < 1:
        return np.empty((0, 3, 2), dtype=np.float64)

    joins = g1_join_points(d_points, join_ratios)
    segments = np.empty((segment_count, 3, 2), dtype=np.float64)
    for i in range(segment_count):
        segments[i, 0] = d_points[0] if i == 0 else joins[i - 1]
        segments[i, 1] = d_points[i + 1]
        segments[i, 2] = d_points[-1] if i == segment_count - 1 else joins[i]
    return segments


def evaluate_bezier(control_points: np.ndarray, t: np.ndarray) -> np.ndarray:
    degree = control_points.shape[0] - 1
    return sum(
        control_points[i] * bernstein(degree, i, t)[:, None] for i in range(degree + 1)
    )


def main() -> None:
    points: list[tuple[float, float]] = []
    join_ratios: list[float] = []
    active_join: int | None = None
    grab_radius_px = 10
    ratio_margin = 0.01

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.subplots_adjust(bottom=0.14)
    ax.set_title("Click to add D points; drag red G1 joins (n=2)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal", adjustable="box")

    clear_ax = fig.add_axes([0.82, 0.06, 0.12, 0.05])
    clear_button = Button(clear_ax, "Clear")

    def redraw(_event=None) -> None:
        ax.clear()
        ax.set_title("Click to add D points; drag red G1 joins (n=2)")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)

        if points:
            data = np.asarray(points, dtype=np.float64)
            joins = g1_join_points(data, np.asarray(join_ratios, dtype=np.float64))
            segments = g1_quadratic_bezier_segments(
                data, np.asarray(join_ratios, dtype=np.float64)
            )

            if len(segments):
                t = np.linspace(0.0, 1.0, 100, dtype=np.float64)
                for segment in segments:
                    curve = evaluate_bezier(segment, t)
                    ax.plot(
                        curve[:, 0],
                        curve[:, 1],
                        color="tab:blue",
                        scalex=False,
                        scaley=False,
                    )
                    ax.plot(
                        segment[:, 0],
                        segment[:, 1],
                        color="0.15",
                        alpha=0.3,
                        linestyle="--",
                        scalex=False,
                        scaley=False,
                    )
                ax.plot(
                    [],
                    [],
                    color="tab:blue",
                    label="G1 Bezier spline",
                )

            ax.plot(
                data[:, 0],
                data[:, 1],
                marker="o",
                color="purple",
                linestyle="None",
                markersize=12,
                label="D points",
                zorder=10,
                scalex=False,
                scaley=False,
            )
            controls = np.vstack((data, joins))
            ax.plot(
                controls[:, 0],
                controls[:, 1],
                marker="o",
                color="0.15",
                linestyle="None",
                markersize=7,
                label="Control points",
                zorder=11,
                scalex=False,
                scaley=False,
            )
            if len(joins):
                ax.plot(
                    joins[:, 0],
                    joins[:, 1],
                    marker="o",
                    color="red",
                    markeredgecolor="0.15",
                    linestyle="None",
                    markersize=9,
                    label="G1 join handles",
                    zorder=12,
                    scalex=False,
                    scaley=False,
                )
            ax.legend()

        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal", adjustable="box")
        fig.canvas.draw_idle()

    def nearest_join(event) -> int | None:
        if (
            not join_ratios
            or event.inaxes is not ax
            or event.x is None
            or event.y is None
        ):
            return None

        data = np.asarray(points, dtype=np.float64)
        joins = g1_join_points(data, np.asarray(join_ratios, dtype=np.float64))
        display_joins = ax.transData.transform(joins)
        distances_squared = np.sum((display_joins - (event.x, event.y)) ** 2, axis=1)
        index = int(np.argmin(distances_squared))
        if distances_squared[index] <= grab_radius_px**2:
            return index
        return None

    def over_d_point(event) -> bool:
        if not points or event.inaxes is not ax or event.x is None or event.y is None:
            return False

        display_points = ax.transData.transform(np.asarray(points, dtype=np.float64))
        distances_squared = np.sum((display_points - (event.x, event.y)) ** 2, axis=1)
        return bool(np.min(distances_squared) <= grab_radius_px**2)

    def move_join(event, index: int) -> None:
        if event.inaxes is not ax or event.xdata is None or event.ydata is None:
            return

        d_points = np.asarray(points, dtype=np.float64)
        start = d_points[index + 1]
        end = d_points[index + 2]
        direction = end - start
        length_squared = float(np.dot(direction, direction))
        if length_squared == 0:
            return

        ratio = float(np.dot(np.array([event.xdata, event.ydata]) - start, direction))
        ratio /= length_squared
        join_ratios[index] = float(np.clip(ratio, ratio_margin, 1 - ratio_margin))
        redraw()

    def on_press(event) -> None:
        nonlocal active_join
        if event.inaxes is not ax or event.button not in (1, 3):
            return

        active_join = nearest_join(event)
        if active_join is not None:
            return
        if event.button != 1:
            return
        if event.xdata is None or event.ydata is None or over_d_point(event):
            return

        point = (float(event.xdata), float(event.ydata))
        if points and np.allclose(point, points[-1]):
            return
        points.append(point)
        if len(points) >= 4:
            join_ratios.append(0.5)
        redraw()

    def on_motion(event) -> None:
        if active_join is not None:
            move_join(event, active_join)

    def on_release(event) -> None:
        nonlocal active_join
        if active_join is not None:
            move_join(event, active_join)
            active_join = None

    def clear_points(_event) -> None:
        points.clear()
        join_ratios.clear()
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    clear_button.on_clicked(clear_points)
    plt.show()


if __name__ == "__main__":
    main()
