#!/usr/bin/env python3

# Authored by GPT-6 Luna

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from ext_bernstein import ext_bernstein


def main() -> None:
    t = np.linspace(0.0, 1.0, 500, dtype=np.float64)
    initial_lambda1 = 0.25
    initial_lambda2 = 0.75
    initial_degree = 3
    max_degree = 12

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.subplots_adjust(bottom=0.25)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\widehat{B}_i^{(n)}(t)$")
    ax.grid(True, alpha=0.25)

    degree_ax = fig.add_axes([0.2, 0.14, 0.65, 0.03])
    lambda1_ax = fig.add_axes([0.2, 0.09, 0.65, 0.03])
    lambda2_ax = fig.add_axes([0.2, 0.04, 0.65, 0.03])
    degree_slider = Slider(
        degree_ax,
        "n",
        1,
        max_degree,
        valinit=initial_degree,
        valstep=1,
    )
    lambda1_slider = Slider(
        lambda1_ax, r"$\lambda_1$", 0.0, 1.0, valinit=initial_lambda1
    )
    lambda2_slider = Slider(
        lambda2_ax, r"$\lambda_2$", 0.0, 1.0, valinit=initial_lambda2
    )

    def update(_value: float) -> None:
        lambda1 = lambda1_slider.val
        lambda2 = lambda2_slider.val
        degree = int(degree_slider.val)

        ax.clear()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"$\widehat{B}_i^{(n)}(t)$")
        ax.grid(True, alpha=0.25)
        ax.set_title(
            rf"Extended basis functions: "
            rf"$n={degree},\ \lambda_1={lambda1:.2f},\ \lambda_2={lambda2:.2f}$"
        )

        if degree == 1 and lambda1 >= lambda2:
            ax.text(
                0.5,
                0.5,
                r"For $n=1$, require $\lambda_1 < \lambda_2$.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        else:
            for i in range(degree + 1):
                curve = ext_bernstein(degree, i, t, lambda1, lambda2)
                (line,) = ax.plot(t, curve)
                peak = int(np.argmax(curve))
                ax.annotate(
                    rf"$\widehat{{B}}_{{{i}}}$",
                    (t[peak], curve[peak]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    color=line.get_color(),
                    fontsize=10,
                )

        fig.canvas.draw_idle()

    lambda1_slider.on_changed(update)
    lambda2_slider.on_changed(update)
    degree_slider.on_changed(update)
    update(0.0)
    plt.show()


if __name__ == "__main__":
    main()
