"""Run a tracker on (a subset of) TAP-Vid / TAPVid-3D and save per-video metrics.

One CSV row per video and method, so the results can be joined with the ground-truth
statistics and used to see on which kind of video a model fails.

Models: vggt, d4rt (2D and 3D); lk, baselines (LK + 4 DINOv3 variants), cotracker3 (2D only).

2D rows also contain, for the evaluated clip (pixels at 256x256, see utils/subset_stats.py):
  vel_mean, vel_p90, acc_mean, occ_pct   ground-truth motion / occlusion of the queried tracks
  err_din, err_occ                       model error before / after a first occlusion

Examples (from the repo root, after the setup in the notebooks):
  # protocol of the first 2D analysis: 25 frames sampled uniformly, queries on frame 0
  python eval.py --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl \
      data/tapvid_rgb_stacking/tapvid_rgb_stacking.pkl --num-frames 25 --query-mode frame0 \
      --model vggt --out results/vggt_80.csv
  python eval.py --benchmark tapvid --data ... --num-frames 25 --query-mode frame0 \
      --subset-file subsets/subset_2d.txt --model baselines --out results/baselines_subset.csv
  python eval.py --benchmark tapvid --data ... --num-frames 25 --query-mode frame0 \
      --subset-file subsets/subset_2d.txt --model d4rt --d4rt-repo third_party/Open-d4rt \
      --d4rt-ckpt checkpoints/OpenD4RT_32CLIP_slim --d4rt-no-amp --out results/d4rt_subset.csv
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

MODELS_2D_ONLY = ("lk", "baselines", "cotracker3")


def build_model(args):
    if args.model == "vggt":
        from models.vggt_tracker import VGGTTracker
        return VGGTTracker(device=args.device, max_frames=args.vggt_max_frames, vis_thresh=args.vis_thresh)
    if args.model == "d4rt":
        from models.d4rt_tracker import D4RTTracker
        return D4RTTracker(repo_dir=args.d4rt_repo, ckpt_dir=args.d4rt_ckpt, device=args.device,
                           vis_thresh=args.vis_thresh, mode=args.d4rt_mode, amp=not args.d4rt_no_amp)
    if args.model == "lk":
        from models.baselines.lk import LKTracker
        return LKTracker()
    if args.model == "baselines":
        from models.baselines.dinov3 import DINOv3Tracker
        return DINOv3Tracker(device=args.device, model_id=args.dinov3_id)
    if args.model == "cotracker3":
        from models.baselines.cotracker import CoTracker3
        return CoTracker3(device=args.device, vis_thresh=args.vis_thresh)
    raise ValueError(args.model)


def file_name(name: str) -> str:
    """Video ids contain '/' (DAVIS/parkour): flat file names for the prediction npz."""
    return name.replace("/", "__")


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


def run_2d(model, args, s: dict, vggt_mode: str) -> dict:
    """Returns {method: (tracks [N,T,2] px at 256, occluded [N,T])}."""
    from dataset.tapvid import convert_xy
    q = s["query_points"]
    video = s["video"]
    if args.input_res == "original" and "video_orig" in s:
        video = s["video_orig"]
    hw_in, hw_eval = video.shape[1:3], s["video"].shape[1:3]
    q_in = q.copy()
    q_in[:, [2, 1]] = convert_xy(q[:, [2, 1]], hw_eval, hw_in)
    if args.model == "vggt":
        out = model.track2d(video, q_in, backward=args.query_mode == "strided", mode=vggt_mode)
    else:
        out = model.track2d(video, q_in)
    if not isinstance(out, dict):
        out = {args.model: out}
    return {k: (convert_xy(tr, hw_in, hw_eval), occ) for k, (tr, occ) in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["tapvid", "tapvid3d"], required=True)
    ap.add_argument("--data", required=True, nargs="+", help="TAP-Vid pkl(s), or the TAPVid-3D root folder")
    ap.add_argument("--model", choices=["vggt", "d4rt", *MODELS_2D_ONLY], required=True)
    ap.add_argument("--out", required=True, help="CSV with one row per video (and method)")
    ap.add_argument("--videos", nargs="*", default=None, help="video ids / npz names (default: all)")
    ap.add_argument("--subset-file", default=None, help="text file, one video id per line")
    ap.add_argument("--sources", nargs="+", default=["adt", "drivetrack", "pstudio"])
    ap.add_argument("--query-mode", choices=["first", "strided", "frame0"], default="first",
                    help="TAP-Vid queries: official first / strided, or frame0 (tracks visible in frame 0)")
    ap.add_argument("--num-frames", type=int, default=0,
                    help="TAP-Vid: sample this many frames uniformly (0 = all frames, official protocol)")
    ap.add_argument("--input-res", choices=["original", "256"], default="original",
                    help="TAP-Vid: frames given to the model (metrics are always at 256x256)")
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
    ap.add_argument("--dinov3-id", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    ap.add_argument("--d4rt-repo", default="third_party/Open-d4rt")
    ap.add_argument("--d4rt-ckpt", default="checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG")
    ap.add_argument("--d4rt-mode", choices=["chain", "anchor"], default="chain")
    ap.add_argument("--d4rt-no-amp", action="store_true",
                    help="run D4RT in fp32 (as the repository's own inference script) instead of bf16/fp16 autocast")
    args = ap.parse_args()
    if args.benchmark == "tapvid3d" and args.model in MODELS_2D_ONLY:
        ap.error(f"--model {args.model} is a 2D baseline")
    vggt_mode = args.vggt_mode if args.vggt_mode != "auto" else ("exact" if args.benchmark == "tapvid" else "shared")

    names = args.videos
    if args.subset_file:
        with open(args.subset_file) as f:
            names = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    from utils.metrics import tapvid3d_metrics, tapvid_metrics
    from utils.subset_stats import clip_motion_stats, error_by_occlusion

    # model first, data second: loading the weights goes through CPU RAM (VGGT ~5 GB in fp32),
    # so the two peaks must not add up on Colab's ~12 GB
    model = build_model(args)
    import gc
    gc.collect()
    if args.benchmark == "tapvid":
        from dataset.tapvid import TapVidDataset
        ds = TapVidDataset(args.data, query_mode=args.query_mode, video_names=names,
                           max_frames=args.max_video_frames, num_frames=args.num_frames,
                           keep_original=args.input_res == "original")
    else:
        from dataset.tapvid3d import TapVid3DDataset
        ds = TapVid3DDataset(args.data[0], sources=args.sources, files=names)

    rows = []
    done = set()
    if os.path.exists(args.out):  # resume: Colab sessions get disconnected
        prev = pd.read_csv(args.out)
        rows = prev.to_dict("records")
        run_col = prev["run"] if "run" in prev else prev["model"]
        done = set(prev.loc[run_col == args.model, "name"])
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
        new_rows, preds = [], {}
        if args.benchmark == "tapvid":
            if len(s["query_points"]) == 0:
                print(f"{name}: no query points with --query-mode {args.query_mode}, skipped")
                continue
            out = run_2d(model, args, s, vggt_mode)
            dt = time.time() - t0
            metric_mode = "first" if args.query_mode == "frame0" else args.query_mode
            gt_stats = clip_motion_stats(s["query_points"], s["target_points"], s["occluded"])
            for method, (tracks, occ) in out.items():
                m = tapvid_metrics(s, tracks, occ, metric_mode)
                diag = error_by_occlusion(s["query_points"], s["target_points"], s["occluded"], tracks)
                new_rows.append({
                    "name": name, "source": name.split("/")[0], "model": method, "run": args.model,
                    "query_mode": args.query_mode, "num_frames_sampled": args.num_frames or None,
                    "input_res": args.input_res, "num_frames": s["video"].shape[0],
                    "num_queries": len(s["query_points"]), "seconds": round(dt, 1),
                    "truncated_to": args.max_video_frames or None, **m, **gt_stats, **diag})
                if len(out) == 1:
                    preds.update({"tracks": tracks, "occluded": occ})
                else:
                    preds.update({f"{method}__tracks": tracks, f"{method}__occluded": occ})
            if args.model == "vggt":
                new_rows[0]["vggt_mode"] = vggt_mode
        else:
            s = truncate_3d(s, args.max_video_frames)
            if args.model == "vggt":
                xyz, vis, uv = model.track3d(s["video"], s["queries_xyt"], mode=vggt_mode)
            else:
                xyz, vis, uv = model.track3d(s["video"], s["queries_xyt"])
            dt = time.time() - t0
            m = tapvid3d_metrics(s, xyz, vis, scalings=("median", "per_trajectory"))
            row = {"name": name, "source": s["source"], "model": args.model, "run": args.model,
                   "num_frames": s["num_frames"], "num_queries": len(s["queries_xyt"]), "seconds": round(dt, 1),
                   "truncated_to": args.max_video_frames or None, **m}
            if args.model == "vggt":
                row["vggt_mode"] = vggt_mode
            new_rows.append(row)
            preds = {"tracks_XYZ": xyz, "visibility": vis, "tracks_2d": uv}
        rows.extend(new_rows)
        key = "average_jaccard" if args.benchmark == "tapvid" else "median/average_jaccard"
        aj = "  ".join(f"{r['model']} AJ={r[key]:.3f}" for r in new_rows)
        print(f"[{len(set(r['name'] for r in rows))}] {name}: {aj}  ({dt:.0f}s)")
        pd.DataFrame(rows).to_csv(args.out, index=False)  # save after every video
        if args.save_preds:
            np.savez_compressed(os.path.join(args.save_preds, f"{file_name(name)}.npz"), **preds)

    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c.endswith("average_jaccard") or c.endswith("average_pts_within_thresh")
            or c.endswith("occlusion_accuracy")]
    print("\nMean over videos:\n" + df.groupby("model")[cols].mean().to_string())
    if "source" in df:
        print("\nPer source:")
        print(df.groupby(["model", "source"])[cols].mean().to_string())


if __name__ == "__main__":
    main()
