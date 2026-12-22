#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector


class EdgePointSelector(PolygonSelector):
    def __init__(self, ax):
        self.edge_points = []
        self._vertex_count = 0
        self._active_edge_point_index = None
        self._active_edge_point_delete_index = None
        self._active_vertex_delete_index = None
        self._open_path = False
        super().__init__(ax, self._update_edge_points)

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
            if (self._active_edge_point_delete_index is None
                    and event.inaxes is self.ax
                    and event.x is not None and event.y is not None):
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
            if self._active_edge_point_index is not None:
                self._move_edge_point(event)
            elif event.inaxes is self.ax and event.x is not None and event.y is not None:
                nearest = self._nearest_edge((event.x, event.y), np.asarray(self.verts))
                if nearest is not None:
                    edge_index, fraction, point, distance_squared = nearest
                    if distance_squared <= self.grab_range**2:
                        marker, = self.ax.plot(
                            *point, marker="o", color="red", linestyle="None",
                            markersize=7, zorder=10, scalex=False, scaley=False)
                        self.edge_points.append((marker, edge_index, fraction))
                        self._vertex_count = len(self.verts)
                        self.ax.figure.canvas.draw_idle()
            self._active_edge_point_index = None
            return

        if event.button == 2 and self._selection_completed:
            if self._active_edge_point_delete_index is not None:
                marker, _, _ = self.edge_points.pop(
                    self._active_edge_point_delete_index)
                marker.remove()
                self.ax.figure.canvas.draw_idle()
            elif self._active_vertex_delete_index is not None:
                self._delete_vertex(self._active_vertex_delete_index)
            self._active_edge_point_delete_index = None
            self._active_vertex_delete_index = None
            return

        super()._release(event)

    def _onmove(self, event):
        if self._active_edge_point_index is not None:
            self._move_edge_point(event)
            return

        moving_vertices = (
            self._active_handle_idx >= 0 or "move_all" in self._state)
        super()._onmove(event)
        if self._open_path and self._selection_completed and moving_vertices:
            self._xys[-1] = self._xys[-2]
            self._draw_polygon()
        if self._selection_completed and moving_vertices:
            self._update_edge_points(self.verts)

    def _on_key_press(self, event):
        if event.key in (" ", "space"):
            if not self._selection_completed:
                if (not ({"move_all", "move_vertex"} & self._state)
                        and len(self._xys) > 1):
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
            return

        super()._on_key_press(event)

    def _nearest_edge_point_index(self, event):
        if (not self.edge_points or event.inaxes is not self.ax
                or event.x is None or event.y is None):
            return None

        display_markers = self.ax.transData.transform([
            (marker.get_xdata()[0], marker.get_ydata()[0])
            for marker, _, _ in self.edge_points
        ])
        distances_squared = np.sum(
            (display_markers - (event.x, event.y))**2, axis=1)
        index = int(np.argmin(distances_squared))
        if distances_squared[index] <= self.grab_range**2:
            return index
        return None

    def _move_edge_point(self, event):
        if (event.inaxes is not self.ax or event.x is None or event.y is None):
            return

        point_index = self._active_edge_point_index
        marker, _, _ = self.edge_points[point_index]
        nearest = self._nearest_edge((event.x, event.y), np.asarray(self.verts))
        if nearest is None:
            return

        edge_index, fraction, point, _ = nearest
        marker.set_data([point[0]], [point[1]])
        self.edge_points[point_index] = marker, edge_index, fraction
        self.ax.figure.canvas.draw_idle()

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

            fraction = np.clip(np.dot(display_point - start, segment) / length_squared, 0, 1)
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

        for marker, edge_index, fraction in self.edge_points:
            if vertex_count_changed:
                marker_position = self.ax.transData.transform(
                    (marker.get_xdata()[0], marker.get_ydata()[0]))
                nearest = self._nearest_edge(marker_position, vertices)
                if nearest is None:
                    marker.remove()
                    continue
                edge_index, fraction, point, _ = nearest
            else:
                start = vertices[edge_index]
                end_index = edge_index + 1 if self._open_path else (edge_index + 1) % len(vertices)
                end = vertices[end_index]
                point = start + fraction * (end - start)

            marker.set_data([point[0]], [point[1]])
            updated_points.append((marker, edge_index, fraction))

        self.edge_points = updated_points
        self._vertex_count = len(vertices)
        self.ax.figure.canvas.draw_idle()

    def _on_key_release(self, event):
        if event.key == self._state_modifier_keys.get("clear"):
            for marker, _, _ in self.edge_points:
                marker.remove()
            self.edge_points.clear()
            self._vertex_count = 0
            self._open_path = False
        super()._on_key_release(event)


fig, ax = plt.subplots()

selector = EdgePointSelector(ax)

print("Click on the figure to create a polygon.")
print("Press the 'esc' key to start a new polygon.")
print("Press space to finish an open path; it remains editable.")
print("Try holding the 'shift' key to move all of the vertices.")
print("Try holding the 'ctrl' key to move a single vertex.")
print("Right-click near an edge to add a red point, or drag an existing point.")
print("Right-clicking does not delete vertices.")
print("Middle-click a red point to delete it, or a vertex if no point is nearby.")

plt.show()
