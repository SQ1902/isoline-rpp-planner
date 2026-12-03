#!/usr/bin/env python3
"""Open RPP heuristic for complete traversal of supplied collection trajectories."""

import argparse
from collections import Counter, OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import cv2
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.map_io import binarize, load_map
from common.rpp_utils import (
    _norm_angle, _safe_mask, robot_to_camera_yaw, save_preview_with_cam,
)


class Navigation:
    """Eight-connected safe raster plus continuous task vertices and required edges."""

    def __init__(self, safe, resolution, ox, oy):
        self.safe = safe.astype(bool)
        self.resolution, self.ox, self.oy = resolution, ox, oy
        self.height, self.width = safe.shape
        self.grid_ids = np.full(safe.shape, -1, dtype=int)
        rows, cols = np.nonzero(safe)
        self.grid_ids[rows, cols] = np.arange(len(rows))
        self.points = list(zip(ox + (cols + 0.5) * resolution,
                               oy + (self.height - rows - 0.5) * resolution))
        self.point_ids = {}
        self.edges = []
        for dc, dr in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            nc, nr = cols + dc, rows + dr
            valid = (nc >= 0) & (nc < self.width) & (nr < self.height)
            c, r, nc, nr = cols[valid], rows[valid], nc[valid], nr[valid]
            valid = self.safe[nr, nc]
            if dc and dr:
                valid &= self.safe[r, nc] & self.safe[nr, c]
            a, b = self.grid_ids[r[valid], c[valid]], self.grid_ids[nr[valid], nc[valid]]
            self.edges.append((a, b, np.full(len(a), math.hypot(dc, dr) * resolution)))
        self.cache = OrderedDict()

    def segment_safe(self, a, b):
        # Test every grid interval and every boundary crossing, including touched corners.
        start = (np.asarray(a) - [self.ox, self.oy]) / self.resolution
        end = (np.asarray(b) - [self.ox, self.oy]) / self.resolution
        delta = end - start
        times = [0.0, 1.0]
        for axis in range(2):
            if abs(delta[axis]) > 1e-12:
                low, high = sorted((start[axis], end[axis]))
                boundaries = np.arange(math.ceil(low), math.floor(high) + 1)
                times.extend(((boundaries - start[axis]) / delta[axis]).tolist())
        times = np.unique(np.clip(times, 0, 1))
        samples = np.concatenate((times, (times[:-1] + times[1:]) / 2))
        for t in samples:
            x, y = start + t * delta
            columns = {math.floor(x)}
            ys = {math.floor(y)}
            if abs(x - round(x)) < 1e-8:
                columns = {round(x) - 1, round(x)}
            if abs(y - round(y)) < 1e-8:
                ys = {round(y) - 1, round(y)}
            for col in columns:
                for grid_y in ys:
                    row = self.height - 1 - grid_y
                    if not (0 <= col < self.width and 0 <= row < self.height and self.safe[row, col]):
                        return False
        return True

    def add_point(self, point):
        key = tuple(round(float(x), 9) for x in point)
        if key in self.point_ids:
            return self.point_ids[key]
        col = math.floor((point[0] - self.ox) / self.resolution)
        row = self.height - 1 - math.floor((point[1] - self.oy) / self.resolution)
        if not (0 <= col < self.width and 0 <= row < self.height and self.safe[row, col]):
            raise ValueError(f"Input point is outside safe free space: {point}")
        grid = int(self.grid_ids[row, col])
        if math.dist(point, self.points[grid]) < 1e-9:
            node = grid
        else:
            node = len(self.points)
            self.points.append(tuple(point))
            self.add_edge(node, grid, math.dist(point, self.points[grid]))
        self.point_ids[key] = node
        return node

    def add_edge(self, a, b, length):
        self.edges.append((np.array([a]), np.array([b]), np.array([length])))

    def build(self):
        a, b, weights = (np.concatenate(parts) for parts in zip(*self.edges))
        # Deduplicate undirected entries by minimum weight, never sum parallel costs.
        count = len(self.points)
        keys = np.minimum(a, b).astype(np.int64) * count + np.maximum(a, b)
        if not len(keys):
            self.matrix = coo_matrix((count, count)).tocsr()
            return
        order = np.argsort(keys)
        keys, weights = keys[order], weights[order]
        starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
        weights = np.minimum.reduceat(weights, starts)
        keys = keys[starts]
        a, b = keys // count, keys % count
        self.matrix = coo_matrix((np.r_[weights, weights], (np.r_[a, b], np.r_[b, a])),
                                 shape=(count, count)).tocsr()

    def shortest(self, sources):
        key = tuple(sorted(set(sources)))
        if key not in self.cache:
            distances, predecessors = dijkstra(
                self.matrix, directed=False, indices=list(key), min_only=True,
                return_predecessors=True,
            )[:2]
            self.cache[key] = (distances, predecessors)
            if len(self.cache) > 64:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def connection(self, sources, targets):
        distances, predecessors = self.shortest(sources)
        target = min(targets, key=lambda node: (distances[node], node))
        if not math.isfinite(distances[target]):
            raise ValueError("Some required trajectories are unreachable from the start")
        path = [target]
        while predecessors[path[-1]] >= 0:
            path.append(int(predecessors[path[-1]]))
        path.reverse()
        return float(distances[target]), path


def build_required(tasks, navigation, step):
    graph = nx.MultiGraph()
    components = []
    required = []
    for task_id, task in enumerate(tasks):
        points = [tuple(p) for p in task['points']]
        headings = task['headings']
        if len(points) != len(headings) or len(points) < 2:
            raise ValueError(f"Task {task_id} has invalid points or headings")
        if not np.all(np.isfinite(points)) or not np.all(np.isfinite(headings)):
            raise ValueError(f"Task {task_id} contains nonfinite coordinates or headings")
        if task.get('is_closed') and points[-1] != points[0]:
            points.append(points[0])
            headings = list(headings) + [headings[0]]
        nodes = set()
        for segment, (a, b) in enumerate(zip(points, points[1:])):
            if not navigation.segment_safe(a, b):
                raise ValueError(f"Task {task_id} segment {segment} crosses unsafe cells")
            length = math.dist(a, b)
            if length < 1e-10:
                continue
            count = max(1, math.ceil(length / step))
            fractions = np.linspace(0, 1, count + 1)
            line = np.asarray(a) + fractions[:, None] * (np.asarray(b) - a)
            ids = [navigation.add_point(p) for p in line]
            delta = _norm_angle(headings[segment + 1] - headings[segment])
            angles = headings[segment] + fractions * delta
            for index, (u, v) in enumerate(zip(ids, ids[1:])):
                edge_id = len(required)
                edge = dict(kind='collection', task=task_id, required_id=edge_id,
                            original_segment=segment, interval=fractions[index:index+2].tolist(),
                            endpoints=(u, v), headings=angles[index:index+2].tolist(),
                            path=[u, v], length=length / count)
                required.append(edge)
                graph.add_edge(u, v, **edge)
                navigation.add_edge(u, v, edge['length'])
                nodes.update((u, v))
        if not nodes:
            raise ValueError(f"Task {task_id} has no nonzero collection edges")
        components.append(sorted(nodes))
    return graph, components, required


def add_connection(graph, path, navigation, copies=1):
    if len(path) < 2:
        return
    length = sum(math.dist(navigation.points[a], navigation.points[b]) for a, b in zip(path, path[1:]))
    for _ in range(copies):
        graph.add_edge(path[0], path[-1], kind='connection', task=-1, required_id=-1,
                       endpoints=(path[0], path[-1]), path=path, length=length)


def open_rpp_route(required_graph, components, navigation, start):
    """MST component connection, then minimum-cost open parity completion."""
    graph = required_graph.copy()
    graph.add_node(start)
    groups = components + [[start]]
    tree = nx.Graph()
    tree.add_nodes_from(range(len(groups)))
    candidates = {}
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            cost, path = navigation.connection(groups[i], groups[j])
            tree.add_edge(i, j, weight=cost)
            candidates[i, j] = path
    links = list(nx.minimum_spanning_edges(tree, data=True))
    for i, j, _ in links:
        add_connection(graph, candidates[min(i, j), max(i, j)], navigation)
    # Zero-length joins already share graph vertices.
    if not nx.is_connected(graph):
        raise ValueError("Required-edge graph is disconnected after component connection")
    odd = {node for node, degree in graph.degree() if degree % 2}
    vertices = sorted(odd | {start})
    metric = nx.Graph()
    metric.add_nodes_from(vertices)
    for i, a in enumerate(vertices):
        distances, _ = navigation.shortest([a])
        for b in vertices[i+1:]:
            metric.add_edge(a, b, weight=float(distances[b]))
    best = None
    for end in sorted(odd | {start}):
        target_odd = set() if end == start else {start, end}
        unmatched = odd ^ target_odd
        matching = nx.min_weight_matching(metric.subgraph(unmatched), weight='weight')
        cost = sum(metric[a][b]['weight'] for a, b in matching)
        candidate = (cost, end, sorted(tuple(sorted(pair)) for pair in matching))
        if best is None or candidate < best:
            best = candidate
    for a, b in best[2]:
        _, path = navigation.connection([a], [b])
        add_connection(graph, path, navigation)
    return graph, dict(component_tree_length_m=sum(d['weight'] for _, _, d in links),
                       parity_completion_length_m=best[0], end_node=best[1],
                       selected_finish=list(navigation.points[best[1]]),
                       optimality='heuristic component tree; exact parity matching for this tree')


def export_route(graph, navigation, start, required, tasks):
    if not nx.has_eulerian_path(graph, source=start):
        raise ValueError("Completed graph has no Euler route from the specified start")
    route = list(nx.eulerian_path(graph, source=start, keys=True))
    waypoints, traversals = [], []
    visits = Counter()
    total = collection = 0.0
    for u, v, key in route:
        edge = graph[u][v][key]
        path = edge['path']
        forward = edge['endpoints'] == (u, v)
        if not forward:
            path = list(reversed(path))
        points = [navigation.points[node] for node in path]
        if edge['kind'] == 'collection':
            visits[edge['required_id']] += 1
            angles = edge['headings'] if forward else list(reversed(edge['headings']))
            collection += edge['length']
        else:
            angles = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(points, points[1:])]
            angles.append(angles[-1])
        begin = len(waypoints)
        # Keep both endpoint orientations when switching between transit and collection.
        for index, point in enumerate(points):
            yaw = _norm_angle(float(angles[index]))
            waypoints.append(dict(x=float(point[0]), y=float(point[1]), robot_yaw=yaw,
                                  camera_yaw=robot_to_camera_yaw(yaw),
                                  is_collection=edge['kind'] == 'collection', source_task_id=edge['task'],
                                  segment_type=edge['kind']))
        traversals.append(dict(required_edge_id=edge['required_id'], source_task_id=edge['task'],
                               waypoint_begin=begin, waypoint_end=len(waypoints)-1,
                               length_m=edge['length'], forward=forward))
        total += edge['length']
    if set(visits) != set(range(len(required))) or any(count != 1 for count in visits.values()):
        raise ValueError("Every required collection edge must be traversed exactly once as collection")
    # Outgoing waypoint labels define the role of each segment in this JSON.
    measured = sum(math.dist((a['x'], a['y']), (b['x'], b['y'])) for a, b in zip(waypoints, waypoints[1:]))
    if not math.isclose(measured, total, abs_tol=1e-7):
        raise ValueError("Exported route length differs from graph traversal length")
    counts = [sum(edge['task'] == task for edge in required) for task in range(len(tasks))]
    finish = [waypoints[-1]['x'], waypoints[-1]['y']]
    return waypoints, traversals, dict(total_length_m=total, collection_length_m=collection,
                                      connection_length_m=total-collection,
                                      required_edges=len(required), covered_required_edges=len(visits),
                                      collection_task_count=len(tasks), complete_collection_task_count=len(tasks),
                                      finish=finish,
                                      returns_to_start=math.dist(finish, navigation.points[start]) < 1e-9,
                                      required_edges_per_task=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traj', required=True)
    parser.add_argument('--map', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--name', default='traj_connected_rpp')
    parser.add_argument('--start-x', type=float, default=0.0)
    parser.add_argument('--start-y', type=float, default=0.0)
    parser.add_argument('--robot-radius', type=float, default=0.35)
    parser.add_argument('--attachment-step', type=float, default=0.5,
                        help='Maximum spacing of candidate attachment points in metres')
    args = parser.parse_args()
    if not math.isfinite(args.attachment_step) or args.attachment_step <= 0:
        raise ValueError('attachment-step must be finite and positive')
    if not math.isfinite(args.robot_radius) or args.robot_radius < 0:
        raise ValueError('robot-radius must be finite and nonnegative')
    if not math.isfinite(args.start_x) or not math.isfinite(args.start_y):
        raise ValueError('start coordinates must be finite')
    output = Path(args.out)
    stem = args.name
    json_path, png_path = output / (stem + '.json'), output / (stem + '_preview.png')
    image, resolution, ox, oy = load_map(args.map)
    tasks = json.loads(Path(args.traj).read_text())['trajectories']
    if not tasks:
        raise ValueError('No collection tasks supplied')
    navigation = Navigation(_safe_mask(binarize(image)[0], args.robot_radius, resolution),
                            resolution, ox, oy)
    graph, components, required = build_required(tasks, navigation, args.attachment_step)
    start = navigation.add_point((args.start_x, args.start_y))
    navigation.build()
    print(f'Open RPP uses {len(tasks)} tasks and {len(required)} required edges', flush=True)
    graph, diagnostic = open_rpp_route(graph, components, navigation, start)
    waypoints, traversals, metrics = export_route(graph, navigation, start, required, tasks)
    for a, b in zip(waypoints, waypoints[1:]):
        if not navigation.segment_safe((a['x'], a['y']), (b['x'], b['y'])):
            raise ValueError('Exported route crosses unsafe cells')
    metadata = dict(planner='open-rpp', map=Path(args.map).name,
                    start=[args.start_x, args.start_y], robot_radius=args.robot_radius,
                    attachment_step_m=args.attachment_step, total_waypoints=len(waypoints),
                    source_traj_sha256=hashlib.sha256(Path(args.traj).read_bytes()).hexdigest(),
                    length_convention='outgoing waypoint labels; required collection edges traversed once',
                    collection_heading_policy='preserve input observation yaw, including reverse traversal',
                    connection_model='8-connected safe grid with continuous endpoint links and task edges',
                    endpoint_policy='free end selected from odd vertices or start of the connected required graph',
                    **metrics)
    data = dict(metadata=metadata, diagnostics=diagnostic, waypoints=waypoints,
                required_edges=required, edge_traversals=traversals)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.' + stem + '-', dir=output) as temporary:
        staged_json, staged_png = Path(temporary) / json_path.name, Path(temporary) / png_path.name
        staged_json.write_text(json.dumps(data, indent=2) + '\n')
        save_preview_with_cam(image, ox, oy, resolution, waypoints,
                              (args.start_x, args.start_y), str(staged_png), 'open-rpp')
        # Generate both outputs before replacing any existing result.
        if not staged_png.is_file():
            raise OSError(f'Preview was not written: {staged_png}')
        os.replace(staged_json, json_path)
        os.replace(staged_png, png_path)
    print(f'Saved {json_path} and {png_path}', flush=True)
    print(json.dumps(metrics), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
