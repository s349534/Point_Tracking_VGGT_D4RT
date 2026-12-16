"""Per-video statistics computed from the ground truth only, to select subsets.

The project (step 3.2) asks for a subset that is not random but represents a
flaw of the models. These statistics turn a qualitative flaw ("fast motion",
"long occlusions", "camera motion", "dynamic objects") into a number per video,
so the subset can be chosen with an explicit, reproducible threshold.

Usage:
  python -m utils.subset_stats --benchmark tapvid   --data data/tapvid_davis/tapvid_davis.pkl --out results/stats_davis.csv
  python -m utils.subset_stats --benchmark tapvid3d --data data/tapvid3d --sources pstudio drivetrack adt --out results/stats_3d.csv
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


def _occlusion_events(occluded: np.ndarray) -> float:
    """Mean number of visible->occluded transitions per track. occluded [N,T]."""
    return float(np.mean(np.sum(~occluded[:, :-1] & occluded[:, 1:], axis=1)))


def tapvid_stats(raw: dict) -> dict:
    """raw: points [N,T,2] px at 256x256, occluded [N,T] (see TapVidDataset.raw)."""
    pts, occ = raw["points"], raw["occluded"]
    N, T = occ.shape
    both = ~occ[:, :-1] & ~occ[:, 1:]                       # visible in t and t+1
    disp = pts[:, 1:] - pts[:, :-1]                          # [N,T-1,2]
    speed = np.linalg.norm(disp, axis=-1)[both]
    # camera-motion proxy: median displacement of all visible points in each frame
    med = np.full((T - 1, 2), np.nan)
    resid = []
    for t in range(T - 1):
        v = both[:, t]
        if v.sum() >= 3:
            med[t] = np.median(disp[v, t], axis=0)
            resid.append(np.linalg.norm(disp[v, t] - med[t], axis=-1))
    resid = np.concatenate(resid) if resid else np.array([np.nan])
    return {
        "name": raw["name"],
        "num_frames": T,
        "num_tracks": N,
        "occlusion_ratio": float(occ.mean()),
        "occlusion_events_per_track": _occlusion_events(occ),
        "speed_mean_px": float(np.mean(speed)) if speed.size else np.nan,
        "speed_p90_px": float(np.percentile(speed, 90)) if speed.size else np.nan,
        "speed_max_px": float(np.max(speed)) if speed.size else np.nan,
        # how much points move in the image overall (camera + objects)
        "global_motion_px": float(np.nanmean(np.linalg.norm(med, axis=-1))),
        # how differently points move from each other (independent / non-rigid motion)
        "relative_motion_px": float(np.nanmean(resid)),
        "path_length_px": float(np.mean(np.nansum(np.where(both, np.linalg.norm(disp, axis=-1), np.nan), axis=1))),
    }


def _after_query(query_points: np.ndarray, T: int) -> np.ndarray:
    """[N,T] True on the frames strictly after each track's query frame."""
    return np.arange(T)[None] > np.round(query_points[:, 0]).astype(int)[:, None]


def clip_motion_stats(query_points: np.ndarray, target_points: np.ndarray, occluded: np.ndarray) -> dict:
    """GT statistics of the queried tracks of one evaluated clip (pixels at 256x256, per
    frame step of the clip, i.e. after any temporal subsampling).

    With all queries on frame 0 ("frame0") these are exactly the statistics of the
    2D VGGT analysis on 80 videos: vel_mean / vel_p90 (displacement between consecutive
    frames where the point is visible in both), acc_mean (change of displacement over
    3 visible frames), occ_pct (occluded share of the frames after the query frame)."""
    occ = occluded
    N, T = occ.shape
    vis = ~occ
    vel_vec = np.diff(target_points, axis=1)                # [N,T-1,2]
    vel = np.linalg.norm(vel_vec, axis=-1)
    both = vis[:, :-1] & vis[:, 1:]
    acc = np.linalg.norm(np.diff(vel_vec, axis=1), axis=-1)  # [N,T-2]
    three = both[:, :-1] & vis[:, 2:]
    after = _after_query(query_points, T)
    return {
        "vel_mean": float(vel[both].mean()) if both.any() else 0.0,
        "vel_p90": float(np.percentile(vel[both], 90)) if both.any() else 0.0,
        "acc_mean": float(acc[three].mean()) if three.any() else 0.0,
        "occ_pct": float(occ[after].mean() * 100.0) if after.any() else 0.0,
    }


def error_by_occlusion(query_points: np.ndarray, target_points: np.ndarray, occluded: np.ndarray,
                       pred_tracks: np.ndarray) -> dict:
    """Diagnosis of a model's 2D error (pixels at 256x256), on visible GT frames after the
    query frame:
      err_din  mean error while the point has never been occluded yet (pure motion)
      err_occ  mean error after the point has been occluded at least once (re-detection)
    None when there are no such frames."""
    N, T = occluded.shape
    after = _after_query(query_points, T)
    dist = np.linalg.norm(pred_tracks - target_points, axis=-1)          # [N,T]
    ever_occ = np.cumsum(occluded & (after | (np.arange(T)[None] == np.round(query_points[:, 0]).astype(int)[:, None])), axis=1) > 0
    m_din = after & ~occluded & ~ever_occ
    m_occ = after & ~occluded & ever_occ
    return {
        "err_din": float(dist[m_din].mean()) if m_din.any() else None,
        "err_occ": float(dist[m_occ].mean()) if m_occ.any() else None,
    }


def tapvid3d_stats(s: dict) -> dict:
    """s: an item of TapVid3DDataset (decode_video=False is enough)."""
    X, vis = s["tracks_xyz"], s["visibility"]               # [T,N,3], [T,N]
    T, N = vis.shape
    both = vis[:-1] & vis[1:]
    step_cam = np.linalg.norm(X[1:] - X[:-1], axis=-1)       # camera-frame motion (includes ego-motion)
    z = X[..., 2][vis]
    # 2D speed at the evaluation resolution (smallest side 256)
    h, w = s["hw"]
    fx, fy, cx, cy = s["intrinsics"] * (256 / min(h, w))
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([X[..., 0] / X[..., 2] * fx + cx, X[..., 1] / X[..., 2] * fy + cy], -1)
    speed2d = np.linalg.norm(uv[1:] - uv[:-1], axis=-1)[both]
    out = {
        "name": s["name"],
        "source": s["source"],
        "num_frames": T,
        "num_tracks": N,
        "height": h,
        "width": w,
        "num_query_frames": int(len(np.unique(s["queries_xyt"][:, 2]))),
        "occlusion_ratio": float(1 - vis.mean()),
        "occlusion_events_per_track": _occlusion_events(~vis.T),
        "depth_median_m": float(np.median(z)) if z.size else np.nan,
        "depth_p90_over_p10": float(np.percentile(z, 90) / max(np.percentile(z, 10), 1e-6)) if z.size else np.nan,
        "speed_cam_mean_m": float(step_cam[both].mean()) if both.any() else np.nan,
        "speed_2d_mean_px": float(np.nanmean(speed2d)) if speed2d.size else np.nan,
        "speed_2d_p90_px": float(np.nanpercentile(speed2d, 90)) if speed2d.size else np.nan,
    }
    # camera motion and object (world) motion: only where extrinsics exist (ADT, DriveTrack).
    # PStudio has a static camera, so its camera frame is already a world frame.
    E = s["extrinsics_w2c"]
    if E is not None:
        c2w = np.linalg.inv(E)
        centers = c2w[:, :3, 3]
        out["cam_translation_per_frame_m"] = float(np.linalg.norm(centers[1:] - centers[:-1], axis=-1).mean())
        R = c2w[:, :3, :3]
        rel = np.einsum("tij,tkj->tik", R[1:], R[:-1])
        ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        out["cam_rotation_per_frame_deg"] = float(ang.mean())
        Xw = np.einsum("tij,tnj->tni", c2w[:, :3, :3], X) + c2w[:, None, :3, 3]
    else:
        out["cam_translation_per_frame_m"] = 0.0
        out["cam_rotation_per_frame_deg"] = 0.0
        Xw = X
    # a track is "dynamic" if it moves more than 5 cm in the world while visible
    disp_w = np.where(vis[..., None], Xw - Xw[np.argmax(vis, axis=0), np.arange(N)][None], np.nan)
    max_disp = np.nanmax(np.linalg.norm(disp_w, axis=-1), axis=0)
    out["dynamic_track_fraction"] = float(np.nanmean(max_disp > 0.05))
    out["world_speed_mean_m"] = float(np.linalg.norm(Xw[1:] - Xw[:-1], axis=-1)[both].mean()) if both.any() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["tapvid", "tapvid3d"], required=True)
    ap.add_argument("--data", required=True, nargs="+", help="TAP-Vid pkl(s), or TAPVid-3D root folder")
    ap.add_argument("--sources", nargs="+", default=["adt", "drivetrack", "pstudio"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    if args.benchmark == "tapvid":
        from dataset.tapvid import TapVidDataset
        ds = TapVidDataset(args.data)
        for name in ds.names:
            rows.append(tapvid_stats(ds.raw(name)))
    else:
        from dataset.tapvid3d import TapVid3DDataset
        ds = TapVid3DDataset(args.data[0], sources=args.sources, decode_video=False)
        for s in ds:
            rows.append(tapvid3d_stats(s))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.describe().T.to_string())
    print(f"Saved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
