#!/usr/bin/env python3

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.map_io import binarize, load_map
from common.visualize import save_preview
from algo_distance.plan import plan


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Distance-transform isoline trajectory planner with headings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--map", required=True, help="ROS map YAML")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--name", default="traj_path", help="Output filename stem")
    parser.add_argument("--start-x", type=float, default=0.0)
    parser.add_argument("--start-y", type=float, default=0.0)
    parser.add_argument("--target-dist", type=float, default=1.0,
                        help="Isoline distance from obstacles (m), default 1.0. "
                             "Also used as narrow corridor threshold: both sides < this => bidirectional")
    parser.add_argument("--band-tol", type=float, default=0.05)
    parser.add_argument("--approx-eps", type=float, default=0.08)
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load the map.
    # ------------------------------------------------------------------
    print(f"[0] Loading map: {args.map}")
    img, res, ox, oy = load_map(args.map)
    h, w = img.shape[:2]
    print(f"    {w}x{h} px  res={res} m  origin=({ox}, {oy})")

    free_mask, occ_mask = binarize(img)
    print(f"    Free: {free_mask.sum()} px  Occupied: {occ_mask.sum()} px")

    start = (args.start_x, args.start_y)

    # ------------------------------------------------------------------
    # Compute the distance transform, extract isolines, and generate trajectories with headings.
    # ------------------------------------------------------------------
    print(f"[1] Computing distance field and extracting isoline @ {args.target_dist}m ...")
    trajectories = plan(
        occ_mask=occ_mask,
        free_mask=free_mask,
        resolution=res,
        ox=ox,
        oy=oy,
        target_dist=args.target_dist,
        band_tol=args.band_tol,
        approx_eps_m=args.approx_eps,
    )
    print(f"    Found {len(trajectories)} trajectory segments")

    # ------------------------------------------------------------------
    # Report per-trajectory statistics.
    # ------------------------------------------------------------------
    dist_map = cv2.distanceTransform((1 - occ_mask).astype(np.uint8),
                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    for i, traj in enumerate(trajectories):
        pts = traj["points"]
        headings = traj.get("headings", [])
        seg_dists = []
        for p in pts:
            col = int((p[0] - ox) / res)
            row = h - 1 - int((p[1] - oy) / res)
            if 0 <= col < w and 0 <= row < h:
                seg_dists.append(float(dist_map[row, col]) * res)

        d_min = min(seg_dists) if seg_dists else 0
        d_max = max(seg_dists) if seg_dists else 0
        d_mean = sum(seg_dists) / len(seg_dists) if seg_dists else 0
        seg_len = sum(math.hypot(b[0]-a[0], b[1]-a[1])
                      for a, b in zip(pts, pts[1:]))
        narrow_tag = " narrow" if traj.get("narrow") else ""
        rev_tag = " reverse" if traj.get("reverse") else ""
        print(f"    traj{i}: {len(pts)}pts  {traj['direction']}"
              f"  area={traj['area_m2']:.2f}m²"
              f"  len={seg_len:.1f}m"
              f"  dist=[{d_min:.2f},{d_max:.2f}]m mean={d_mean:.2f}m"
              f"  headings={len(headings)}{narrow_tag}{rev_tag}"
              f"  bbox=[{min(p[0] for p in pts):.2f},{min(p[1] for p in pts):.2f}]-"
              f"[{max(p[0] for p in pts):.2f},{max(p[1] for p in pts):.2f}]")

    # ------------------------------------------------------------------
    # Check obstacle clearance across all trajectory points.
    # ------------------------------------------------------------------
    all_points = []
    for traj in trajectories:
        all_points.extend(traj["points"])

    on_occ = 0
    below_r = 0
    all_dists = []
    for p in all_points:
        col = int((p[0] - ox) / res)
        row = h - 1 - int((p[1] - oy) / res)
        if 0 <= col < w and 0 <= row < h:
            d = float(dist_map[row, col]) * res
            all_dists.append(d)
            if occ_mask[row, col]:
                on_occ += 1
            if d < 0.35:
                below_r += 1
    if all_dists:
        print(f"[2] Safety: on_occ={on_occ}/{len(all_points)}"
              f"  below_0.35m={below_r}/{len(all_points)}"
              f"  dist=[{min(all_dists):.2f},{max(all_dists):.2f}]m"
              f"  mean={sum(all_dists)/len(all_dists):.2f}m")

    # ------------------------------------------------------------------
    # Export trajectories and headings as JSON.
    # ------------------------------------------------------------------
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "map": str(Path(args.map).name),
            "planner": "distance_isoline_trajectory",
            "target_dist": args.target_dist,
            "narrow_threshold": args.target_dist,  # Keep consistent with target_dist.
            "start": list(start),
            "num_trajectories": len(trajectories),
        },
        "trajectories": [
            {
                "index": i,
                "direction": t["direction"],
                "narrow": bool(t.get("narrow", False)),
                "reverse": bool(t.get("reverse", False)),
                "is_closed": bool(t.get("is_closed", False)),
                "area_m2": round(t["area_m2"], 3),
                "num_points": len(t["points"]),
                "points": [[round(p[0], 4), round(p[1], 4)] for p in t["points"]],
                "headings": [round(h, 4) for h in t.get("headings", [])],
            }
            for i, t in enumerate(trajectories)
        ],
    }

    json_path = out_dir / f"{args.name}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"JSON saved: {json_path}")

    # ------------------------------------------------------------------
    # Save a preview with camera viewing-direction markers.
    # ------------------------------------------------------------------
    preview_path = out_dir / f"{args.name}_preview.png"
    save_preview(img, ox, oy, res, trajectories, start, str(preview_path))

    return 0


if __name__ == "__main__":
    sys.exit(main())
