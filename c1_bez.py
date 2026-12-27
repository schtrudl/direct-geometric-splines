#!/usr/bin/env python3

# Authored by GPT-6 Luna based on MATLAB files

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

from bernstein import bernstein


def uniform_parameter_intervals(segment_count: int) -> np.ndarray:
    return np.ones(segment_count, dtype=np.float64)


def parameter_intervals(d_points: np.ndarray, alpha: float) -> np.ndarray:
    segment_count = len(d_points) - 2
    if segment_count < 1:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if alpha == 0:
        return uniform_parameter_intervals(segment_count)
    chord_lengths = np.linalg.norm(
        np.diff(d_points[: segment_count + 1], axis=0), axis=1
    )
    return chord_lengths**alpha


def c1_quadratic_bezier_segments(
    d_points: np.ndarray, delta_u: np.ndarray | None = None
) -> np.ndarray:
    if d_points.ndim != 2 or d_points.shape[1] != 2:
        raise ValueError("D points must be an N by 2 array")

    segment_count = len(d_points) - 2
    if segment_count < 1:
        return np.empty((0, 3, 2), dtype=np.float64)

    if delta_u is None:
        delta_u = uniform_parameter_intervals(segment_count)
    if (
        delta_u.shape != (segment_count,)
        or not np.all(np.isfinite(delta_u))
        or np.any(delta_u <= 0)
    ):
        raise ValueError("delta_u must contain one positive interval per segment")

    joins = [
        (delta_u[i] * d_points[i] + delta_u[i - 1] * d_points[i + 1])
        / (delta_u[i - 1] + delta_u[i])
        for i in range(1, segment_count)
    ]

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

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.subplots_adjust(bottom=0.18)
    ax.set_title("Click to add D points (n=2, α=0.00)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal", adjustable="box")

    alpha_ax = fig.add_axes([0.2, 0.08, 0.55, 0.04])
    alpha_slider = Slider(alpha_ax, r"$\alpha$", 0.0, 1.0, valinit=0.0, valfmt="%.2f")
    clear_ax = fig.add_axes([0.82, 0.06, 0.12, 0.05])
    clear_button = Button(clear_ax, "Clear")

    def redraw(_event=None) -> None:
        ax.clear()
        alpha = alpha_slider.val
        ax.set_title(f"Click to add D points (n=2, alpha={alpha:.2f})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)

        if points:
            data = np.asarray(points, dtype=np.float64)
            delta_u = parameter_intervals(data, alpha)
            segments = c1_quadratic_bezier_segments(data, delta_u)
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
            if len(segments):
                for index, segment in enumerate(segments):
                    ax.plot(
                        segment[:, 0],
                        segment[:, 1],
                        marker="o",
                        color="0.15",
                        linestyle="None",
                        markersize=7,
                        label="Control points" if index == 0 else "_nolegend_",
                        zorder=11,
                        scalex=False,
                        scaley=False,
                    )
                ax.plot(
                    [],
                    [],
                    color="tab:blue",
                    label="C1 Bezier spline",
                )
            ax.legend()

        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal", adjustable="box")
        fig.canvas.draw_idle()

    def add_point(event) -> None:
        if event.inaxes is not ax or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return

        point = (float(event.xdata), float(event.ydata))
        if points and np.allclose(point, points[-1]):
            return
        points.append(point)
        redraw()

    def clear_points(_event) -> None:
        points.clear()
        redraw()

    fig.canvas.mpl_connect("button_press_event", add_point)
    alpha_slider.on_changed(redraw)
    clear_button.on_clicked(clear_points)
    plt.show()


if __name__ == "__main__":
    main()
