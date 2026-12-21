#!/usr/bin/env python3

# Reproduce Fig 2 (with additional annotations) from the paper G1 smooth variable-degree splines with direct geometric control
# Authored by GPT-6 Luna

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ext_bernstein import ext_bernstein


def main() -> None:
    t = np.linspace(0.0, 1.0, 500, dtype=np.float64)
    columns = [
        (
            r"Fixed $\lambda_2=0.8$"
            "\n"
            r"$\lambda_1=0,\ 0.3,\ 0.6,\ 0.8$",
            [(0.0, 0.8), (0.3, 0.8), (0.6, 0.8), (0.8, 0.8)],
        ),
        (
            r"Fixed $\lambda_1=0.2$"
            "\n"
            r"$\lambda_2=0.4,\ 0.7,\ 0.9,\ 1.0$",
            [(0.2, 0.4), (0.2, 0.7), (0.2, 0.9), (0.2, 1.0)],
        ),
        (
            r"Symmetric pairs ($\lambda_1+\lambda_2=1$)"
            "\n"
            r"$(0,1),\ (0.2,0.8),\ (0.5,0.5),\ (0.3,0.7)$",
            [(0.0, 1.0), (0.2, 0.8), (0.5, 0.5), (0.3, 0.7)],
        ),
        (
            r"Asymmetric pairs ($\lambda_1+\lambda_2\ne1$)"
            "\n"
            r"$(0.2,0.5),\ (0.4,0.9),\ (0.6,0.3),\ (0.1,0.6)$",
            [(0.2, 0.5), (0.4, 0.9), (0.6, 0.3), (0.1, 0.6)],
        ),
    ]
    colors = ["red", "green", "blue", "magenta", "cyan"]
    line_styles = ["-", "--", ":", "-."]
    degrees = [2, 3, 4]

    fig, axes = plt.subplots(
        len(degrees), len(columns), figsize=(17, 10), sharex=True, sharey=True
    )
    fig.suptitle("Extended basis functions", fontsize=16)

    for column, (title, parameter_pairs) in enumerate(columns):
        axes[0, column].set_title(title, fontsize=10)

    for row, n in enumerate(degrees):
        for column, (_, parameter_pairs) in enumerate(columns):
            ax = axes[row, column]
            for i in range(n + 1):
                curves = [
                    ext_bernstein(n, i, t, lambda1, lambda2)
                    for lambda1, lambda2 in parameter_pairs
                ]
                invariant = all(np.allclose(curves[0], curve) for curve in curves[1:])
                selected_curves = curves[:1] if invariant else curves
                selected_styles = ["-"] if invariant else line_styles
                for curve, line_style in zip(selected_curves, selected_styles):
                    ax.plot(
                        t,
                        curve,
                        color=colors[i],
                        linestyle=line_style,
                        linewidth=1.7,
                    )

            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.05)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.grid(True, alpha=0.25)
            if row == len(degrees) - 1:
                ax.set_xlabel("$t$")
            if column == 0:
                ax.set_ylabel(f"$n={n}$\n$ f_i^{{(n)}}(t)$")

    basis_handles = [
        Line2D([0], [0], color=colors[i], linewidth=2, label=rf"$f_{i}^{{(n)}}$")
        for i in range(5)
    ]
    style_handles = [
        Line2D([0], [0], color="black", linestyle=style, label=f"{position} listed")
        for style, position in zip(line_styles, ["1st", "2nd", "3rd", "4th"])
    ]
    fig.legend(
        handles=basis_handles + style_handles,
        loc="lower center",
        ncol=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.88, bottom=0.12, wspace=0.16, hspace=0.22
    )
    fig.savefig(
        Path(__file__).with_name("repro_fig2.pdf"),
        format="pdf",
        metadata={
            "Title": "Extended basis functions",
            "Creator": "repro_fig2.py",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.show()


if __name__ == "__main__":
    main()
