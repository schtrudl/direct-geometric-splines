#!/usr/bin/env python3

# Interactive
# Authored by GPT-6 Luna except for the draw_curve part

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import PolygonSelector

from curve import design2math, plot_curve
from data import read_vertex_file, write_vertex_file
from param import param


class EdgePointSelector(PolygonSelector):
    _point_tolerance_px = 1.0

    def __init__(self, ax, label_red_points=False):
        self.edge_points = []
        self.edge_point_labels = []
        self.label_red_points = label_red_points
        self.vertex_labels = []
        self._vertex_count = 0
        self.curve = None
        self._active_edge_point_index = None
        self._active_edge_point_delete_index = None
        self._active_vertex_delete_index = None
        self._open_path = False
        super().__init__(ax, self._update_edge_points)
        self.curve_data = {"vertices": [], "edge_ratios": [], "closed": False}
        self._update_curve_data()
        self.ax.figure.canvas.mpl_connect("resize_event", self._on_resize)

    def _press(self, event):
        if event.button == 3 and self._selection_completed:
            self._active_handle_idx = -1
            self._active_edge_point_index = self._nearest_edge_point_index(event)
            return

        if event.button == 2 and self._selection_completed:
            self._active_handle_idx = -1
            self._active_edge_point_index = None
            self._active_edge_point_delete_index = self._nearest_edge_point_index(event)
            self._active_vertex_delete_index = None
            if (
                self._active_edge_point_delete_index is None
                and event.inaxes is self.ax
                and event.x is not None
                and event.y is not None
            ):
                vertex_index, distance = self._polygon_handles.closest(event.x, event.y)
                if distance < self.grab_range:
                    self._active_vertex_delete_index = vertex_index
            return

        self._active_edge_point_index = None
        self._active_edge_point_delete_index = None
        self._active_vertex_delete_index = None
        super()._press(event)

    def _release(self, event):
        if event.button == 3 and self._selection_completed:
            changed = False
            if self._active_edge_point_index is not None:
                self._move_edge_point(event)
                changed = True
            elif (
                event.inaxes is self.ax and event.x is not None and event.y is not None
            ):
                nearest = self._nearest_edge((event.x, event.y), np.asarray(self.verts))
                if nearest is not None:
                    edge_index, fraction, point, distance_squared = nearest
                    if (
                        distance_squared <= self.grab_range** 2
                        and self._is_valid_red_point(point)
                    ):
                        (marker,) = self.ax.plot(
                            *point,
                            marker="o",
                            color="red",
                            linestyle="None",
                            markersize=7,
                            zorder=10,
                            scalex=False,
                            scaley=False,
                        )
                        self.edge_points.append((marker, edge_index, fraction))
                        self._vertex_count = len(self.verts)
                        self.ax.figure.canvas.draw_idle()
                        changed = True
            self._active_edge_point_index = None
            if changed:
                self._update_curve_data()
                self._draw_curve()
            return

        if event.button == 2 and self._selection_completed:
            changed = False
            if self._active_edge_point_delete_index is not None:
                marker, _, _ = self.edge_points.pop(
                    self._active_edge_point_delete_index
                )
                marker.remove()
                self.ax.figure.canvas.draw_idle()
                changed = True
            elif self._active_vertex_delete_index is not None:
                self._delete_vertex(self._active_vertex_delete_index)
                changed = True
            self._active_edge_point_delete_index = None
            self._active_vertex_delete_index = None
            if changed:
                self._update_curve_data()
                self._draw_curve()
            return

        super()._release(event)
        self._update_curve_data()
        self._draw_curve()

    def _onmove(self, event):
        if self._active_edge_point_index is not None:
            self._move_edge_point(event)
            self._draw_curve()
            return

        moving_vertices = self._active_handle_idx >= 0 or "move_all" in self._state
        super()._onmove(event)
        if self._open_path and self._selection_completed and moving_vertices:
            self._xys[-1] = self._xys[-2]
            self._draw_polygon()
        if self._selection_completed and moving_vertices:
            self._update_edge_points(self.verts)
            self._draw_curve()

    def _on_key_press(self, event):
        if event.key in (" ", "space"):
            if not self._selection_completed:
                if (
                    not ({"move_all", "move_vertex"} & self._state)
                    and len(self._xys) > 1
                ):
                    self._xys.pop()
                if self._xys:
                    self._xys.append(self._xys[-1])
                    self._open_path = True
                    self._selection_completed = True
                    self._vertex_count = len(self.verts)
                    self._draw_polygon()
            self._state.clear()
            self._active_handle_idx = -1
            self._active_edge_point_index = None
            self._update_curve_data()
            self._draw_curve()
            return

        super()._on_key_press(event)

    def _nearest_edge_point_index(self, event):
        if (
            not self.edge_points
            or event.inaxes is not self.ax
            or event.x is None
            or event.y is None
        ):
            return None

        display_markers = self.ax.transData.transform(
            [
                (marker.get_xdata()[0], marker.get_ydata()[0])
                for marker, _, _ in self.edge_points
            ]
        )
        distances_squared = np.sum((display_markers - (event.x, event.y)) ** 2, axis=1)
        index = int(np.argmin(distances_squared))
        if distances_squared[index] <= self.grab_range**2:
            return index
        return None

    def _move_edge_point(self, event):
        if event.inaxes is not self.ax or event.x is None or event.y is None:
            return

        point_index = self._active_edge_point_index
        marker, _, _ = self.edge_points[point_index]
        nearest = self._nearest_edge((event.x, event.y), np.asarray(self.verts))
        if nearest is None:
            return

        edge_index, fraction, point, _ = nearest
        if not self._is_valid_red_point(point, exclude_index=point_index):
            return

        marker.set_data([point[0]], [point[1]])
        self.edge_points[point_index] = marker, edge_index, fraction
        self.ax.figure.canvas.draw_idle()
        self._update_curve_data()

    def _delete_vertex(self, vertex_index):
        vertex_count = len(self.verts)
        if self._open_path:
            incident_edges = set()
            if vertex_index > 0:
                incident_edges.add(vertex_index - 1)
            if vertex_index < vertex_count - 1:
                incident_edges.add(vertex_index)
        else:
            incident_edges = {(vertex_index - 1) % vertex_count, vertex_index}

        remaining_points = []
        for marker, edge_index, fraction in self.edge_points:
            if edge_index in incident_edges:
                marker.remove()
            else:
                remaining_points.append((marker, edge_index, fraction))
        self.edge_points = remaining_points

        self._active_handle_idx = -1
        if self._open_path:
            vertices = list(self.verts)
            vertices.pop(vertex_index)
            if vertices:
                self._xys = vertices + [vertices[-1]]
            else:
                self._xys = [(0, 0)]
                self._selection_completed = False
                self._open_path = False
            self._draw_polygon()
        else:
            self._remove_vertex(vertex_index)
            self._draw_polygon()

        self._update_edge_points(self.verts)

    def _nearest_edge(self, display_point, vertices):
        edge_count = len(vertices) - 1 if self._open_path else len(vertices)
        if edge_count < 1:
            return None

        display_vertices = self.ax.transData.transform(vertices)
        display_point = np.asarray(display_point)
        closest = None
        closest_distance_squared = np.inf

        for index in range(edge_count):
            end_index = index + 1 if self._open_path else (index + 1) % len(vertices)
            start = display_vertices[index]
            end = display_vertices[end_index]
            segment = end - start
            length_squared = np.dot(segment, segment)
            if length_squared == 0:
                continue

            fraction = np.clip(
                np.dot(display_point - start, segment) / length_squared, 0, 1
            )
            point = start + fraction * segment
            distance_squared = np.dot(display_point - point, display_point - point)
            if distance_squared <= closest_distance_squared:
                data_start = vertices[index]
                data_end = vertices[end_index]
                data_point = data_start + fraction * (data_end - data_start)
                closest = index, fraction, data_point
                closest_distance_squared = distance_squared

        if closest is None:
            return None
        return *closest, closest_distance_squared

    def _update_edge_points(self, vertices):
        vertices = np.asarray(vertices)
        vertex_count_changed = len(vertices) != self._vertex_count
        updated_points = []
        updated_positions = []

        for marker, edge_index, fraction in self.edge_points:
            if vertex_count_changed:
                marker_position = self.ax.transData.transform(
                    (marker.get_xdata()[0], marker.get_ydata()[0])
                )
                nearest = self._nearest_edge(marker_position, vertices)
                if nearest is None:
                    marker.remove()
                    continue
                edge_index, fraction, point, _ = nearest
            else:
                start = vertices[edge_index]
                end_index = (
                    edge_index + 1
                    if self._open_path
                    else (edge_index + 1) % len(vertices)
                )
                end = vertices[end_index]
                point = start + fraction * (end - start)

            if not self._is_valid_red_point(point, existing_points=updated_positions):
                marker.remove()
                continue

            marker.set_data([point[0]], [point[1]])
            updated_points.append((marker, edge_index, fraction))
            updated_positions.append(point)

        self.edge_points = updated_points
        self._vertex_count = len(vertices)
        self.ax.figure.canvas.draw_idle()
        self._update_curve_data()

    def _is_valid_red_point(self, point, exclude_index=None, existing_points=None):
        display_point = self.ax.transData.transform(point)
        vertices = np.asarray(self.verts)
        if len(vertices):
            display_vertices = self.ax.transData.transform(vertices)
            for index, vertex in enumerate(display_vertices):
                at_open_endpoint = self._open_path and index in (0, len(vertices) - 1)
                if (
                    not at_open_endpoint
                    and np.sum((display_point - vertex) ** 2)
                    <= self._point_tolerance_px**2
                ):
                    return False

        if existing_points is None:
            existing_points = [
                (marker.get_xdata()[0], marker.get_ydata()[0])
                for index, (marker, _, _) in enumerate(self.edge_points)
                if index != exclude_index
            ]
        display_points = self.ax.transData.transform(existing_points)
        return not (
            len(display_points)
            and np.any(
                np.sum((display_points - display_point) ** 2, axis=1)
                <= self._point_tolerance_px**2
            )
        )

    def _update_curve_data(self):
        """Store vertices and edge ratios; the final edge wraps when closed."""
        vertices = [tuple(map(float, point)) for point in self.verts]
        self._update_vertex_labels(vertices)
        self._update_edge_point_labels()
        closed = self._selection_completed and not self._open_path
        edge_count = len(vertices) if closed else max(0, len(vertices) - 1)
        edge_ratios = [[] for _ in range(edge_count)]

        for _, edge_index, ratio in self.edge_points:
            if 0 <= edge_index < edge_count:
                edge_ratios[edge_index].append(float(ratio))

        self.curve_data = {
            "vertices": vertices,
            "edge_ratios": [sorted(ratios) for ratios in edge_ratios],
            "closed": closed,
        }

    def _update_edge_point_labels(self):
        if not self.label_red_points:
            for label in self.edge_point_labels:
                label.remove()
            self.edge_point_labels.clear()
            return

        while len(self.edge_point_labels) > len(self.edge_points):
            self.edge_point_labels.pop().remove()

        for marker, _, _ in self.edge_points[len(self.edge_point_labels) :]:
            point = marker.get_xdata()[0], marker.get_ydata()[0]
            if len(self.edge_point_labels) < len(self.edge_points):
                self.edge_point_labels.append(
                    self.ax.annotate(
                        "",
                        point,
                        xytext=(4, -8),
                        textcoords="offset points",
                        fontsize=16,
                        color="red",
                        zorder=11,
                    )
                )

        ordered_points = sorted(
            enumerate(self.edge_points),
            key=lambda item: (item[1][1], item[1][2]),
        )
        for label_index, (point_index, (marker, _, _)) in enumerate(ordered_points):
            label = self.edge_point_labels[point_index]
            label.xy = marker.get_xdata()[0], marker.get_ydata()[0]
            label.set_text(f"$T_{{{label_index}}}$")

    def _choose_vertex_file(self, save: bool) -> str:
        root = tk.Tk()
        root.withdraw()
        try:
            if save:
                return filedialog.asksaveasfilename(
                    parent=root,
                    defaultextension=".txt",
                    filetypes=[("Vertex files", "*.txt"), ("All files", "*.*")],
                )
            return filedialog.askopenfilename(
                parent=root,
                filetypes=[("Vertex files", "*.txt"), ("All files", "*.*")],
            )
        finally:
            root.destroy()

    def save_vertices(self):
        path = self._choose_vertex_file(save=True)
        if not path:
            return
        try:
            write_vertex_file(
                path,
                self.curve_data["vertices"],
                self.curve_data["edge_ratios"],
                self.curve_data["closed"],
            )
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save vertex file", str(error))

    def load_vertices(self, path: str | Path | None = None):
        if path is None:
            path = self._choose_vertex_file(save=False)
        if not path:
            return
        try:
            vertices, edge_ratios, closed = read_vertex_file(path)
        except (OSError, UnicodeDecodeError, ValueError) as error:
            messagebox.showerror("Could not load vertex file", str(error))
            return

        self.set_vertices(vertices, edge_ratios, closed)

    def set_vertices(self, vertices, edge_ratios, closed):
        for marker, _, _ in self.edge_points:
            marker.remove()
        self.edge_points.clear()

        self._selection_completed = bool(vertices)
        self._open_path = bool(vertices) and not closed
        if vertices:
            end_point = vertices[0] if closed else vertices[-1]
            self._xys = vertices + [end_point]
        else:
            self._xys = [(0.0, 0.0)]
        self._vertex_count = len(vertices)
        self._active_handle_idx = -1
        self._active_edge_point_index = None
        self._active_edge_point_delete_index = None
        self._active_vertex_delete_index = None
        self._state.clear()

        for edge_index, ratios in enumerate(edge_ratios):
            start = np.asarray(vertices[edge_index])
            end_index = (edge_index + 1) % len(vertices) if closed else edge_index + 1
            end = np.asarray(vertices[end_index])
            for ratio in ratios:
                point = start + ratio * (end - start)
                (marker,) = self.ax.plot(
                    *point,
                    marker="o",
                    color="red",
                    linestyle="None",
                    markersize=7,
                    zorder=10,
                    scalex=False,
                    scaley=False,
                )
                self.edge_points.append((marker, edge_index, ratio))

        self._draw_polygon()
        self._update_curve_data()
        self._draw_curve()
        if vertices:
            self._fit_vertices(vertices)
        self.ax.figure.canvas.draw_idle()

    def _fit_vertices(self, vertices):
        points = np.asarray(vertices)
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        center = (minimum + maximum) / 2
        viewport = self.ax.get_position(original=True)
        figure_width, figure_height = self.ax.figure.get_size_inches()
        viewport_aspect = (
            viewport.width * figure_width / (viewport.height * figure_height)
        )
        half_width = max(
            (maximum[0] - minimum[0]) / 2,
            (maximum[1] - minimum[1]) * viewport_aspect / 2,
            0.5,
            viewport_aspect / 2,
        )
        half_height = half_width / viewport_aspect
        half_width *= 1.05
        half_height *= 1.05
        self.ax.set_xlim(center[0] - half_width, center[0] + half_width)
        self.ax.set_ylim(center[1] - half_height, center[1] + half_height)

    def _on_resize(self, _event):
        if self.curve_data["vertices"]:
            self._fit_vertices(self.curve_data["vertices"])
            self.ax.figure.canvas.draw_idle()

    def _update_vertex_labels(self, vertices):
        while len(self.vertex_labels) > len(vertices):
            self.vertex_labels.pop().remove()

        for index, point in enumerate(vertices):
            if index == len(self.vertex_labels):
                self.vertex_labels.append(
                    self.ax.annotate(
                        f"$P_{{{index}}}$",
                        point,
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=16,
                        color="black",
                        zorder=11,
                    )
                )
            else:
                label = self.vertex_labels[index]
                label.xy = point
                label.set_text(f"$P_{{{index}}}$")

    def _draw_curve(self):
        if self.curve is not None:
            for segment_lines in self.curve:
                for line in segment_lines:
                    line.remove()
            self.curve = None
        self.ax.set_prop_cycle(None)
        data = design2math(
            self.curve_data["vertices"],
            self.curve_data["edge_ratios"],
            self.curve_data["closed"],
        )
        if data is None:
            return
        P, n, lambdas = data
        u = param(P, n, lambdas=lambdas)
        self.curve = plot_curve(self.ax, P, n, u, lambdas, scalex=False, scaley=False)

    def _on_key_release(self, event):
        if event.key == self._state_modifier_keys.get("clear"):
            for marker, _, _ in self.edge_points:
                marker.remove()
            self.edge_points.clear()
            self._vertex_count = 0
            self._open_path = False
        super()._on_key_release(event)
        self._update_curve_data()
        self._draw_curve()


def main():
    parser = argparse.ArgumentParser(
        description="Edit geometric spline control points."
    )
    parser.add_argument(
        "vertex_file",
        nargs="?",
        type=Path,
        help="vertex file to load when the editor starts",
    )
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="save the loaded vertex file as a PDF and exit",
    )
    parser.add_argument(
        "--label-red-points",
        action="store_true",
        help="label red points as T_i",
    )
    args = parser.parse_args()

    if args.snapshot and args.vertex_file is None:
        parser.error("--snapshot requires a vertex_file")

    initial_data = None
    if args.vertex_file is not None:
        try:
            initial_data = read_vertex_file(args.vertex_file)
        except (OSError, UnicodeDecodeError, ValueError) as error:
            parser.error(f"Could not load {args.vertex_file}: {error}")

    fig, ax = plt.subplots()
    toolbar = getattr(fig.canvas.manager, "toolbar", None)
    has_toolbar = toolbar is not None and hasattr(toolbar, "append")
    if args.snapshot:
        fig.subplots_adjust(left=0.05, right=0.95, bottom=0.06, top=0.95)
    elif not has_toolbar:
        fig.subplots_adjust(top=0.9)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal", adjustable="datalim")
    selector = EdgePointSelector(ax, label_red_points=args.label_red_points)
    if initial_data is not None:
        selector.set_vertices(*initial_data)

    if args.snapshot:
        snapshot_path = args.vertex_file.with_suffix(".pdf")
        try:
            fig.savefig(
                snapshot_path,
                format="pdf",
                metadata={
                    "Title": "Geometric spline snapshot",
                    "Creator": "mach.py",
                    "CreationDate": None,
                    "ModDate": None,
                },
            )
        except (OSError, ValueError) as error:
            parser.error(f"Could not save snapshot {snapshot_path}: {error}")
        return

    if has_toolbar:
        from gi.repository import Gtk

        load_button = Gtk.Button(label="Load")
        save_button = Gtk.Button(label="Save")
        load_button.connect("clicked", lambda _button: selector.load_vertices())
        save_button.connect("clicked", lambda _button: selector.save_vertices())
        toolbar.append(load_button)
        toolbar.append(save_button)
    else:
        from matplotlib.widgets import Button

        load_button_ax = fig.add_axes([0.78, 0.92, 0.09, 0.05])
        save_button_ax = fig.add_axes([0.88, 0.92, 0.09, 0.05])
        load_button = Button(load_button_ax, "Load")
        save_button = Button(save_button_ax, "Save")
        load_button.on_clicked(lambda _event: selector.load_vertices())
        save_button.on_clicked(lambda _event: selector.save_vertices())

    print("Click on the figure to create a polygon.")
    print("Press space to finish it as open path.")
    print("Press the 'esc' key to start a new polygon.")
    # print("Try holding the 'shift' key to move all of the vertices.")
    # print("Try holding the 'ctrl' key to move a single vertex.")
    print("Use the Load and Save buttons to open or save vertex files.")
    print("Repeat the first point at the end of a file to mark a closed path.")
    print("Right-click near an edge to add a red point, or drag an existing point.")
    print("Middle-click deletes a red point or a vertex.")

    plt.show()


if __name__ == "__main__":
    main()
