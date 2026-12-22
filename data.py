#!/usr/bin/env python3

# Authored by GPT-6 Luna

import ast
from pathlib import Path

import numpy as np


def parse_vertex_file(
    text: str,
) -> tuple[list[tuple[float, float]], list[list[float]], bool]:
    vertices = []
    edge_ratios = []
    pending_ratios = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("("):
            try:
                point = ast.literal_eval(line)
            except (SyntaxError, ValueError) as error:
                raise ValueError(f"Invalid point on line {line_number}") from error
            if (
                not isinstance(point, tuple)
                or len(point) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    for value in point
                )
            ):
                raise ValueError(f"Expected a finite 2D point on line {line_number}")
            if vertices:
                edge_ratios.append(pending_ratios)
                pending_ratios = []
            vertices.append(tuple(map(float, point)))
            continue

        if not vertices:
            raise ValueError(f"Edge ratio before first point on line {line_number}")
        try:
            ratio = float(line)
        except ValueError as error:
            raise ValueError(f"Invalid edge ratio on line {line_number}") from error
        if not np.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"Edge ratio out of range on line {line_number}")
        pending_ratios.append(ratio)

    if pending_ratios:
        raise ValueError("The final point cannot have edge ratios")

    closed = len(vertices) > 1 and vertices[-1] == vertices[0]
    if closed:
        vertices.pop()
        if len(vertices) < 2:
            raise ValueError("A closed path must contain at least two points")

    for ratios in edge_ratios:
        if any(start >= end for start, end in zip(ratios, ratios[1:])):
            raise ValueError("Edge ratios must be in strictly increasing order")

    expected_edges = len(vertices) if closed else max(0, len(vertices) - 1)
    if len(edge_ratios) != expected_edges:
        raise ValueError("The file has an invalid number of edge-ratio groups")
    return vertices, edge_ratios, closed


def format_vertex_file(
    vertices: list[tuple[float, float]],
    edge_ratios: list[list[float]],
    closed: bool,
) -> str:
    lines = []
    for index, point in enumerate(vertices):
        lines.append(repr(point))
        if index < len(edge_ratios):
            lines.extend(str(ratio) for ratio in edge_ratios[index])
    if closed and vertices:
        lines.append(repr(vertices[0]))
    return "\n".join(lines) + ("\n" if lines else "")


def read_vertex_file(
    path: str | Path,
) -> tuple[list[tuple[float, float]], list[list[float]], bool]:
    with open(path, encoding="utf-8") as vertex_file:
        return parse_vertex_file(vertex_file.read())


def write_vertex_file(
    path: str | Path,
    vertices: list[tuple[float, float]],
    edge_ratios: list[list[float]],
    closed: bool,
) -> None:
    with open(path, "w", encoding="utf-8") as vertex_file:
        vertex_file.write(format_vertex_file(vertices, edge_ratios, closed))
