#!/usr/bin/env python3

import math

import cv2
import numpy as np


def compute_distance_field(occ_mask: np.ndarray, resolution: float) -> np.ndarray:
    """Compute each free cell's Euclidean distance to the nearest inaccessible cell, in meters."""
    free_for_dt = (1 - occ_mask).astype(np.uint8)
    dist_px = cv2.distanceTransform(free_for_dt, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dist_px * resolution


def extract_isoline_contours(dist_m: np.ndarray,
                              free_mask: np.ndarray,
                              target_dist: float,
                              band_tol: float = 0.05
                              ) -> list[np.ndarray]:
    """Extract all isolines with marching squares as Nx1x2 floating-point pixel coordinates.

    Open curves retain both endpoints; closed curves repeat the first point at the end.
    Retain the original 20-pixel minimum component size for distance-band denoising.
    """
    band = ((dist_m >= target_dist - band_tol)
            & (dist_m <= target_dist + band_tol)
            & (free_mask == 1)).astype(np.uint8)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    cleaned = np.zeros_like(band)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] >= 20:
            cleaned[labels == lbl] = 1

    # Edges are ordered top, right, bottom, left. At saddle points, keep
    # diagonally adjacent regions with higher distance values separate.
    edge_pairs = (
        (), ((0, 3),), ((0, 1),), ((1, 3),),
        ((1, 2),), ((0, 3), (1, 2)), ((0, 2),), ((2, 3),),
        ((2, 3),), ((0, 2),), ((0, 1), (2, 3)), ((1, 2),),
        ((1, 3),), ((0, 1),), ((0, 3),), (),
    )
    high = dist_m > target_dist
    cases = (high[:-1, :-1].astype(np.uint8)
             + 2 * high[:-1, 1:] + 4 * high[1:, 1:] + 8 * high[1:, :-1])
    nearby = (cleaned[:-1, :-1] | cleaned[:-1, 1:]
              | cleaned[1:, 1:] | cleaned[1:, :-1])
    valid = (free_mask[:-1, :-1] & free_mask[:-1, 1:]
             & free_mask[1:, 1:] & free_mask[1:, :-1])
    rows, cols = np.where((cases > 0) & (cases < 15) & (nearby > 0) & (valid > 0))
    coordinates = {}
    adjacency = {}

    for row, col in zip(rows.tolist(), cols.tolist()):
        corners = ((row, col), (row, col + 1), (row + 1, col + 1), (row + 1, col))
        crossings = {}
        for pair in edge_pairs[cases[row, col]]:
            nodes = []
            for edge in pair:
                if edge not in crossings:
                    a = corners[edge]
                    b = corners[(edge + 1) % 4]
                    va, vb = float(dist_m[a]), float(dist_m[b])
                    fraction = (target_dist - va) / (vb - va)
                    # Merge nearly coincident crossings caused by floating-point
                    # errors to avoid spurious short segments and duplicate edges.
                    key = (round(a[1] + fraction * (b[1] - a[1]), 5),
                           round(a[0] + fraction * (b[0] - a[0]), 5))
                    crossings[edge] = key
                    coordinates[key] = key
                nodes.append(crossings[edge])
            a, b = nodes
            if a != b:
                adjacency.setdefault(a, set()).add(b)
                adjacency.setdefault(b, set()).add(a)

    # Trace open curves from endpoints or junctions first, then the remaining
    # loops. Emit each graph edge only once.
    contours = []
    visited = set()

    def trace(start, neighbor):
        path = [coordinates[start]]
        previous, current = start, neighbor
        while True:
            visited.add(frozenset((previous, current)))
            path.append(coordinates[current])
            if current == start or len(adjacency[current]) != 2:
                break
            following = next(node for node in adjacency[current] if node != previous)
            if frozenset((current, following)) in visited:
                break
            previous, current = current, following
        return np.asarray(path, dtype=np.float32).reshape(-1, 1, 2)

    starts = [node for node, neighbors in adjacency.items() if len(neighbors) != 2]
    for start in starts + list(adjacency):
        for neighbor in sorted(adjacency[start]):
            if frozenset((start, neighbor)) not in visited:
                contours.append(trace(start, neighbor))
    return contours


def _within_distance_band(points: np.ndarray, dist_m: np.ndarray,
                          target_dist: float, band_tol: float) -> bool:
    """Sample the distance field along each segment to reject simplification shortcuts with insufficient clearance."""
    for a, b in zip(points[:-1, 0], points[1:, 0]):
        count = max(2, int(np.ceil(np.linalg.norm(b - a) * 4)) + 1)
        samples = np.linspace(a, b, count)
        x, y = samples.T
        cols, rows = np.floor(x).astype(int), np.floor(y).astype(int)
        right = np.minimum(cols + 1, dist_m.shape[1] - 1)
        below = np.minimum(rows + 1, dist_m.shape[0] - 1)
        dx, dy = x - cols, y - rows
        distances = ((1 - dx) * (1 - dy) * dist_m[rows, cols]
                     + dx * (1 - dy) * dist_m[rows, right]
                     + (1 - dx) * dy * dist_m[below, cols]
                     + dx * dy * dist_m[below, right])
        if np.any(np.abs(distances - target_dist) > band_tol + 1e-6):
            return False
    return True


def _signed_area_px(contour: np.ndarray) -> float:
    """Compute signed shoelace area after flipping image y; positive means CCW in world coordinates."""
    pts = contour[:, 0]
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += (x1 - x0) * (y1 + y0)
    return s / 2.0


def _compute_obstacle_direction(col: int, row: int,
                                 dist_m: np.ndarray, occ_mask: np.ndarray,
                                 resolution: float) -> float:
    """Estimate the direction toward the nearest obstacle at (col, row).

    The distance-field gradient points away from obstacles; negate it to point
    toward them. Return atan2(dy, dx) in radians in the world frame, with y up.
    """
    h, w = occ_mask.shape
    # Estimate the gradient from neighboring distance values.
    # Increasing distance points away from obstacles.
    gx = 0.0
    gy = 0.0
    for dc, dr in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nc, nr = col + dc, row + dr
        if 0 <= nc < w and 0 <= nr < h:
            # Image rows increase downward, so world dy = -dr.
            val = dist_m[nr, nc] if dist_m[nr, nc] > 0 else 0.001
            gx += dc * val
            gy += -dr * val  # World y increases upward.

    # Negate the gradient to point toward the obstacle.
    obs_dx = -gx
    obs_dy = -gy
    if abs(obs_dx) < 1e-9 and abs(obs_dy) < 1e-9:
        return 0.0
    return math.atan2(obs_dy, obs_dx)


def _heading_from_obstacle_direction(obs_dir: float) -> float:
    """Derive the robot heading from the obstacle direction.

    Camera direction = heading - pi/2 = obstacle direction.
    Therefore, heading = obstacle direction + pi/2.
    """
    return obs_dir + math.pi / 2


def _check_both_sides_obstacle(col: int, row: int, heading: float,
                               dist_m: np.ndarray, threshold: float,
                               resolution: float) -> bool:
    """Check for obstacles within threshold on both sides of a waypoint.

    Sample one point along each left/right normal at a distance of threshold.
    Return True if both samples have obstacle distances below threshold.
    This flags narrow regions for potential observation from both directions;
    it does not generate reverse trajectories.
    """
    h, w = dist_m.shape
    sample_px = int(threshold / resolution)

    results = []
    for side_angle in [heading + math.pi / 2, heading - math.pi / 2]:
        dx = math.cos(side_angle)
        dy = math.sin(side_angle)
        sc = col + int(dx * sample_px)
        sr = row + int(-dy * sample_px)
        if not (0 <= sc < w and 0 <= sr < h):
            results.append(False)
            continue
        d = dist_m[sr, sc] if dist_m[sr, sc] > 0 else 0
        results.append(d < threshold)

    return results[0] and results[1]


def contours_to_trajectories(contours: list[np.ndarray],
                              dist_m: np.ndarray,
                              occ_mask: np.ndarray,
                              ox: float, oy: float, res: float, h: int,
                              approx_eps_m: float = 0.08,
                              narrow_threshold: float = 2.0,
                              band_tol: float = 0.05
                              ) -> list[dict]:
    """Convert isoline contours into trajectory segments with headings.

    Set narrow_threshold to the same value as target_dist.
    At each waypoint, check both sides for obstacles within narrow_threshold.
    Use these checks to annotate narrow corridors, emitting each geometric
    trajectory only once.
    """
    eps_px = approx_eps_m / res
    trajectories = []

    for cnt in contours:
        is_closed = np.array_equal(cnt[0], cnt[-1])
        approx = cnt
        tolerance = eps_px
        for _ in range(8):
            candidate = cv2.approxPolyDP(cnt, tolerance, closed=is_closed)
            if is_closed and len(candidate) < 3:
                tolerance *= 0.5
                continue
            if is_closed:
                candidate = np.concatenate((candidate, candidate[:1]))
            if _within_distance_band(candidate, dist_m, narrow_threshold, band_tol):
                approx = candidate
                break
            tolerance *= 0.5
        pts_px = approx[:, 0]
        if len(pts_px) < 2:
            continue

        area = _signed_area_px(approx) if is_closed else 0.0
        area_m2 = abs(area) * res * res
        is_ccw = area > 0

        pts_world = []
        headings = []
        narrow_flags = []

        for pt in pts_px:
            col, row = int(round(float(pt[0]))), int(round(float(pt[1])))
            wx = (float(pt[0]) + 0.5) * res + ox
            wy = oy + (h - float(pt[1]) - 0.5) * res
            pts_world.append((wx, wy))

            obs_dir = _compute_obstacle_direction(col, row, dist_m, occ_mask, res)
            heading = _heading_from_obstacle_direction(obs_dir)
            headings.append(heading)

            # Check both sides using narrow_threshold, which equals target_dist.
            narrow = _check_both_sides_obstacle(col, row, heading, dist_m,
                                                narrow_threshold, res)
            narrow_flags.append(narrow)

        # Mark the trajectory as narrow if both-side checks pass at >50% of waypoints.
        narrow_ratio = sum(narrow_flags) / len(narrow_flags) if narrow_flags else 0
        is_narrow = narrow_ratio > 0.5

        traj = {
            "points": pts_world,
            "headings": headings,
            "direction": "CCW" if is_ccw else "CW",
            "area_m2": area_m2,
            "narrow": is_narrow,
            "narrow_ratio": round(narrow_ratio, 2),
            "reverse": False,
            "is_closed": is_closed,
        }
        trajectories.append(traj)

    # Emit each geometric trajectory once without automatic reverse copies.
    # Represent bidirectional observation as explicit multi-view collection tasks.
    trajectories.sort(key=lambda t: t["area_m2"], reverse=True)
    return trajectories


def plan(occ_mask: np.ndarray,
         free_mask: np.ndarray,
         resolution: float,
         ox: float,
         oy: float,
         target_dist: float = 1.0,
         band_tol: float = 0.05,
         approx_eps_m: float = 0.08,
         ) -> list[dict]:
    """Run the full pipeline: distance field, isolines, then trajectories with headings.

    Use target_dist as narrow_threshold: a side with perpendicular clearance
    greater than target_dist is expected to have its own isoline coverage,
    rather than requiring bidirectional observation on this trajectory.
    """
    h = occ_mask.shape[0]
    if not math.isfinite(target_dist) or target_dist <= 0:
        raise ValueError("target_dist must be finite and positive")
    if not math.isfinite(band_tol) or band_tol < 0:
        raise ValueError("band_tol must be finite and nonnegative")
    if not math.isfinite(approx_eps_m) or approx_eps_m < 0:
        raise ValueError("approx_eps_m must be finite and nonnegative")

    dist_m = compute_distance_field(occ_mask, resolution)
    contours = extract_isoline_contours(dist_m, free_mask, target_dist, band_tol)
    trajectories = contours_to_trajectories(
        contours, dist_m, occ_mask, ox, oy, resolution, h,
        approx_eps_m, narrow_threshold=target_dist, band_tol=band_tol
    )
    return trajectories
