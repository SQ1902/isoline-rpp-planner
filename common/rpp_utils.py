#!/usr/bin/env python3
"""Angle, safe-grid and preview helpers used by the Open RPP connector."""

import math

import cv2
import numpy as np

CAMERA_MOUNT_OFFSET = -math.pi / 2

def robot_to_camera_yaw(robot_yaw):
    """Convert the robot heading to the camera viewing direction in the world frame."""
    return _norm_angle(robot_yaw + CAMERA_MOUNT_OFFSET)


def _norm_angle(a):
    """Normalize an angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def _safe_mask(free_mask, robot_radius_m, res):
    r_px = int(math.ceil(robot_radius_m / res))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r_px+1,)*2)
    return cv2.erode(free_mask, kernel)


def save_preview_with_cam(img, ox, oy, res, waypoints, start, out_path, title=""):
    """Save a PNG preview of the map, route, and camera viewing directions.

    Collection segments are green; connection segments are light blue.
    Direction markers use camera_yaw, share one color, and are spaced along the route.
    """
    h, w = img.shape[:2]
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[img==254] = [220,220,220]
    vis[img==205] = [100,100,130]
    vis[img==0] = [20,20,20]

    GREEN = (0,200,0)      # Collection segments.
    LIGHT_BLUE = (160,160,0) # Connection segments.
    ARROW = (255,255,0)    # Camera viewing-direction markers (cyan in BGR).

    def w2p(x, y):
        col = int((x-ox)/res); row = h-1-int((y-oy)/res)
        return max(0,min(w-1,col)), max(0,min(h-1,row))

    # Draw route segments colored by segment_type.
    for i in range(len(waypoints)-1):
        a = (waypoints[i]["x"], waypoints[i]["y"])
        b = (waypoints[i+1]["x"], waypoints[i+1]["y"])
        st = waypoints[i]["segment_type"]
        color = GREEN if st == "collection" else LIGHT_BLUE
        cv2.line(vis, w2p(*a), w2p(*b), color, 2)

    # Draw camera_yaw markers using a nominal spacing of about 1 m.
    arrow_spacing_m = 1.0
    arrow_len_px = 6
    accum_dist = 0.0
    last_arrow_pt = None

    for i, wp in enumerate(waypoints):
        pt = (wp["x"], wp["y"])
        if last_arrow_pt is not None:
            accum_dist += math.hypot(pt[0]-last_arrow_pt[0], pt[1]-last_arrow_pt[1])
        if accum_dist >= arrow_spacing_m or last_arrow_pt is None:
            accum_dist = 0.0
            last_arrow_pt = pt
            cam_yaw = wp["camera_yaw"]
            pc = w2p(*pt)
            dx = math.cos(cam_yaw)
            dy = math.sin(cam_yaw)
            ex = int(pc[0] + dx * arrow_len_px)
            ey = int(pc[1] - dy * arrow_len_px)  # Image y increases downward.
            cv2.line(vis, pc, (ex, ey), ARROW, 1, cv2.LINE_AA)

    # Mark the start position.
    if start:
        sp = w2p(*start)
        cv2.circle(vis, sp, 7, (0,220,220), -1)
        cv2.putText(vis, "S", (sp[0]+8, sp[1]-5),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, (0,220,220), 1)

    # Draw the legend.
    legends = [
        ("Collection", GREEN),
        ("Connection", LIGHT_BLUE),
        ("Camera dir", ARROW),
    ]
    for i, (label, color) in enumerate(legends):
        y0 = 16 + i * 16
        cv2.rectangle(vis, (6, y0-8), (18, y0+4), color, -1)
        cv2.putText(vis, label, (22, y0+2),
                    cv2.FONT_HERSHEY_PLAIN, 0.85, (240,240,240), 1)

    if title:
        cv2.putText(vis, title, (w-130, 14),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, (255,255,255), 1)

    cv2.imwrite(str(out_path), vis)
    print(f"Preview saved: {out_path}")


