"""Run VGGT or D4RT on (a subset of) TAP-Vid / TAPVid-3D and save per-video metrics.

One CSV row per video, so the results can be joined with utils/subset_stats.py
and used to see on which kind of video a model fails.

Examples (from the repo root, after the setup in notebooks/01_subset_exploration.ipynb):
  python eval.py --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl \
      --model vggt --videos breakdance dance-twirl blackswan --out results/vggt_davis.csv
  python eval.py --benchmark tapvid3d --data data/tapvid3d --sources pstudio \
      --model d4rt --d4rt-repo third_party/Open-d4rt \
      --d4rt-ckpt checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG --out results/d4rt_pstudio.csv
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd


def build_model(args):
    if args.model == "vggt":
        from models.vggt_tracker import VGGTTracker
        return VGGTTracker(device=args.device, max_frames=args.vggt_max_frames, vis_thresh=args.vis_thresh)
    from models.d4rt_tracker import D4RTTracker
    return D4RTTracker(repo_dir=args.d4rt_repo, ckpt_dir=args.d4rt_ckpt, device=args.device,
                       vis_thresh=args.vis_thresh, mode=args.d4rt_mode)


def truncate_3d(s: dict, n: int) -> dict:
    """Keep the first n frames and only the queries whose query frame is < n."""
    if n <= 0 or s["num_frames"] <= n:
        return s
    keep = s["queries_xyt"][:, 2] < n
    keep &= s["visibility"][:n].any(axis=0)
    s = dict(s)
    s["video"] = s["video"][:n]
    s["tracks_xyz"] = s["tracks_xyz"][:n][:, keep]
    s["visibility"] = s["visibility"][:n][:, keep]
    s["queries_xyt"] = s["queries_xyt"][keep]
    if s["extrinsics_w2c"] is not None:
        s["extrinsics_w2c"] = s["extrinsics_w2c"][:n]
    s["num_frames"] = n
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["tapvid", "tapvid3d"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["vggt", "d4rt"], required=True)
    ap.add_argument("--out", required=True, help="CSV with one row per video")
    ap.add_argument("--videos", nargs="*", default=None, help="video / npz names (default: all)")
    ap.add_argument("--subset-file", default=None, help="text file, one video name per line")
    ap.add_argument("--sources", nargs="+", default=["adt", "drivetrack", "pstudio"])
    ap.add_argument("--query-mode", choices=["first", "strided"], default="first")
    ap.add_argument("--max-video-frames", type=int, default=0,
                    help="truncate videos (exploration only: changes the protocol, logged in the CSV)")
    ap.add_argument("--save-preds", default=None, help="folder for per-video prediction npz (qualitatives)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vis-thresh", type=float, default=0.5)
    ap.add_argument("--vggt-max-frames", type=int, default=32, help="VGGT window size (GPU memory)")
    ap.add_argument("--vggt-mode", choices=["auto", "exact", "shared"], default="auto",
                    help="exact: one VGGT pass per query frame; shared: backbone once per window, "
                         "tracker per query frame (much faster with many query frames). "
                         "auto: exact for TAP-Vid, shared for TAPVid-3D")
    ap.add_argument("--d4rt-repo", default="third_party/Open-d4rt")
    ap.add_argument("--d4rt-ckpt", default="checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG")
    ap.add_argument("--d4rt-mode", choices=["chain", "anchor"], default="chain")
    args = ap.parse_args()
    vggt_mode = args.vggt_mode if args.vggt_mode != "auto" else ("exact" if args.benchmark == "tapvid" else "shared")

    names = args.videos
    if args.subset_file:
        with open(args.subset_file) as f:
            names = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    if args.benchmark == "tapvid":
        from dataset.tapvid import TapVidDataset
        ds = TapVidDataset(args.data, query_mode=args.query_mode, video_names=names,
                           max_frames=args.max_video_frames)
    else:
        from dataset.tapvid3d import TapVid3DDataset
        ds = TapVid3DDataset(args.data, sources=args.sources, files=names)

    from utils.metrics import tapvid3d_metrics, tapvid_metrics

    model = build_model(args)
    rows = []
    done = set()
    if os.path.exists(args.out):  # resume: Colab sessions get disconnected
        prev = pd.read_csv(args.out)
        rows = prev.to_dict("records")
        done = set(prev["name"])
        print(f"Resuming: {len(done)} videos already in {args.out}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.save_preds:
        os.makedirs(args.save_preds, exist_ok=True)

    for i in range(len(ds)):
        name = ds.names[i] if args.benchmark == "tapvid" else os.path.splitext(os.path.basename(ds.paths[i]))[0]
        if name in done:
            continue
        s = ds[i]
        t0 = time.time()
        if args.benchmark == "tapvid":
            if args.model == "vggt":
                tracks, occ = model.track2d(s["video"], s["query_points"], backward=args.query_mode == "strided",
                                            mode=vggt_mode)
            else:
                tracks, occ = model.track2d(s["video"], s["query_points"])
            dt = time.time() - t0
            m = tapvid_metrics(s, tracks, occ, args.query_mode)
            row = {"name": name, "num_frames": s["video"].shape[0], "num_queries": len(s["query_points"])}
            preds = {"tracks": tracks, "occluded": occ}
        else:
            s = truncate_3d(s, args.max_video_frames)
            if args.model == "vggt":
                xyz, vis, uv = model.track3d(s["video"], s["queries_xyt"], mode=vggt_mode)
            else:
                xyz, vis, uv = model.track3d(s["video"], s["queries_xyt"])
            dt = time.time() - t0
            m = tapvid3d_metrics(s, xyz, vis, scalings=("median", "per_trajectory"))
            row = {"name": name, "source": s["source"], "num_frames": s["num_frames"],
                   "num_queries": len(s["queries_xyt"])}
            preds = {"tracks_XYZ": xyz, "visibility": vis, "tracks_2d": uv}
        if args.model == "vggt":
            row["vggt_mode"] = vggt_mode
        row.update({"model": args.model, "seconds": round(dt, 1),
                    "truncated_to": args.max_video_frames or None, **m})
        rows.append(row)
        key = "average_jaccard" if args.benchmark == "tapvid" else "median/average_jaccard"
        print(f"[{len(rows)}] {name}: AJ={m[key]:.3f}  ({dt:.0f}s)")
        pd.DataFrame(rows).to_csv(args.out, index=False)  # save after every video
        if args.save_preds:
            np.savez_compressed(os.path.join(args.save_preds, f"{name}.npz"), **preds)

    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c.endswith("average_jaccard") or c.endswith("average_pts_within_thresh")
            or c.endswith("occlusion_accuracy")]
    print("\nMean over videos:\n" + df[cols].mean().to_string())
    if "source" in df:
        print("\nPer source (the official average weights the 3 sources equally):")
        print(df.groupby("source")[cols].mean().to_string())


if __name__ == "__main__":
    main()
