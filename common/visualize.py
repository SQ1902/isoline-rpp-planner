#!/usr/bin/env python3

import math

import cv2
import numpy as np


def save_preview(img: np.ndarray,
                 ox: float, oy: float, res: float,
                 trajectories: list[dict],
                 start: tuple[float, float] | None,
                 out_path: str) -> None:

    h, w = img.shape[:2]

    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[img == 254] = [220, 220, 220]  # White -> light gray (free space).
    vis[img == 205] = [100, 100, 130]  # Gray -> muted background (inaccessible).
    vis[img == 0]   = [20,  20,  20]   # Black -> near-black (obstacles).

    COLORS = [
        (200, 0, 200),    # Magenta.
        (0, 180, 255),    # Orange.
        (0, 220, 100),    # Green.
        (255, 100, 0),    # Blue.
        (200, 200, 0),    # Cyan.
        (255, 0, 100),    # Purple.
        (100, 255, 255),  # Pale yellow.
        (255, 255, 100),  # Light cyan.
    ]

    def w2p(x: float, y: float) -> tuple[int, int]:
        col = int((x - ox) / res)
        row = h - 1 - int((y - oy) / res)
        row = max(0, min(h - 1, row))
        col = max(0, min(w - 1, col))
        return col, row

    for si, traj in enumerate(trajectories):
        color = COLORS[si % len(COLORS)]
        pts = traj["points"]
        headings = traj.get("headings", [])

        # Draw the trajectory segments.
        if len(pts) >= 2:
            for a, b in zip(pts, pts[1:]):
                cv2.line(vis, w2p(*a), w2p(*b), color, 2)

        # Draw viewing-direction markers at sampled waypoints.
        arrow_step = max(1, len(pts) // 15)
        arrow_len_px = 5  # Direction marker length in pixels.
        for i in range(0, len(pts), arrow_step):
            if i >= len(headings):
                break
            px, py = pts[i]
            heading = headings[i]
            # Draw the right-facing camera direction: heading - pi/2.
            cam_dir = heading - math.pi / 2
            # Convert the world direction to image coordinates by flipping y.
            dx = math.cos(cam_dir)
            dy = math.sin(cam_dir)
            pc = w2p(px, py)
            # Marker endpoint: world (dx, dy) becomes image (dx, -dy).
            end_x = int(pc[0] + dx * arrow_len_px)
            end_y = int(pc[1] - dy * arrow_len_px)
            # Use a short line instead of a thick arrowedLine marker.
            cv2.line(vis, pc, (end_x, end_y), color, 1, cv2.LINE_AA)
            # Mark the waypoint position with a small dot.
            cv2.circle(vis, pc, 1, color, -1)

    if start is not None:
        sp = w2p(*start)
        cv2.circle(vis, sp, 7, (0, 220, 0), -1)
        cv2.putText(vis, "S", (sp[0] + 8, sp[1] - 5),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, (0, 220, 0), 1)

    # Draw the legend.
    for i, traj in enumerate(trajectories):
        color = COLORS[i % len(COLORS)]
        y0 = 16 + i * 16
        cv2.rectangle(vis, (6, y0 - 8), (18, y0 + 4), color, -1)
        label = f"traj{i}"
        if traj.get("reverse"):
            label += " (rev)"
        if traj.get("narrow"):
            label += " (narrow)"
        cv2.putText(vis, label, (22, y0 + 2),
                    cv2.FONT_HERSHEY_PLAIN, 0.85, (240, 240, 240), 1)

    cv2.imwrite(str(out_path), vis)
    print(f"Preview saved: {out_path}")
