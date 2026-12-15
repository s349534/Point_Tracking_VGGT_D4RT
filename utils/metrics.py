"""Benchmark metrics, as single per-video entry points.

- tapvid_metrics: port of compute_tapvid_metrics from tapnet
  (tapnet/tapvid/evaluation_datasets.py, Apache 2.0). The original file imports
  tensorflow, so the function body is copied here unchanged.
- tapvid3d_metrics: wraps the verbatim copy in utils/tapvid3d_metrics.py with
  the same preprocessing as tapnet/tapvid3d/evaluation/evaluate_model.py.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from utils.tapvid3d_metrics import compute_tapvid3d_metrics


def compute_tapvid_metrics(
    query_points: np.ndarray,
    gt_occluded: np.ndarray,
    gt_tracks: np.ndarray,
    pred_occluded: np.ndarray,
    pred_tracks: np.ndarray,
    query_mode: str,
    get_trackwise_metrics: bool = False,
) -> Mapping[str, np.ndarray]:
    """Official TAP-Vid metrics. Inputs are batched: [b, n, ...], pixels at 256x256.

    query_points [b,n,3] as [t,y,x]; gt/pred tracks [b,n,t,2] as [x,y];
    occluded [b,n,t] bool.
    """
    summing_axis = (2,) if get_trackwise_metrics else (1, 2)
    metrics = {}
    eye = np.eye(gt_tracks.shape[2], dtype=np.int32)
    if query_mode == "first":
        query_frame_to_eval_frames = np.cumsum(eye, axis=1) - eye
    elif query_mode == "strided":
        query_frame_to_eval_frames = 1 - eye
    else:
        raise ValueError("Unknown query mode " + query_mode)

    query_frame = np.round(query_points[..., 0]).astype(np.int32)
    evaluation_points = query_frame_to_eval_frames[query_frame] > 0

    occ_acc = np.sum(
        np.equal(pred_occluded, gt_occluded) & evaluation_points, axis=summing_axis
    ) / np.sum(evaluation_points, axis=summing_axis)
    metrics["occlusion_accuracy"] = occ_acc

    visible = np.logical_not(gt_occluded)
    pred_visible = np.logical_not(pred_occluded)
    all_frac_within, all_jaccard = [], []
    for thresh in [1, 2, 4, 8, 16]:
        within_dist = np.sum(np.square(pred_tracks - gt_tracks), axis=-1) < np.square(thresh)
        is_correct = np.logical_and(within_dist, visible)
        count_correct = np.sum(is_correct & evaluation_points, axis=summing_axis)
        count_visible_points = np.sum(visible & evaluation_points, axis=summing_axis)
        frac_correct = count_correct / count_visible_points
        metrics["pts_within_" + str(thresh)] = frac_correct
        all_frac_within.append(frac_correct)

        true_positives = np.sum(is_correct & pred_visible & evaluation_points, axis=summing_axis)
        gt_positives = np.sum(visible & evaluation_points, axis=summing_axis)
        false_positives = (~visible) & pred_visible
        false_positives = false_positives | ((~within_dist) & pred_visible)
        false_positives = np.sum(false_positives & evaluation_points, axis=summing_axis)
        jaccard = true_positives / (gt_positives + false_positives)
        metrics["jaccard_" + str(thresh)] = jaccard
        all_jaccard.append(jaccard)
    metrics["average_jaccard"] = np.mean(np.stack(all_jaccard, axis=1), axis=1)
    metrics["average_pts_within_thresh"] = np.mean(np.stack(all_frac_within, axis=1), axis=1)
    return metrics


def tapvid_metrics(sample: dict, pred_tracks: np.ndarray, pred_occluded: np.ndarray,
                   query_mode: str) -> dict[str, float]:
    """Metrics of one TAP-Vid video. pred_tracks [N,T,2] (x,y px at 256), pred_occluded [N,T]."""
    m = compute_tapvid_metrics(
        query_points=sample["query_points"][None],
        gt_occluded=sample["occluded"][None],
        gt_tracks=sample["target_points"][None],
        pred_occluded=pred_occluded[None],
        pred_tracks=pred_tracks[None],
        query_mode=query_mode,
    )
    return {k: float(v[0]) for k, v in m.items()}


def tapvid3d_metrics(sample: dict, pred_tracks_xyz: np.ndarray, pred_visibility: np.ndarray,
                     scalings=("median",), eval_resolution: int = 256) -> dict[str, float]:
    """Metrics of one TAPVid-3D video, as in tapnet's evaluate_model.py.

    pred_tracks_xyz [T,N,3] in the camera frame of each frame; pred_visibility [T,N].
    Intrinsics are rescaled so that the smallest side is `eval_resolution` (256),
    which sets the depth-adaptive thresholds. "median" is the main metric of the paper.
    Keys are prefixed with the scaling, e.g. "median/average_jaccard" (= 3D-AJ),
    "median/average_pts_within_thresh" (= APD), "median/occlusion_accuracy" (= OA).
    """
    h, w = sample["hw"]
    intr = sample["intrinsics"] * (eval_resolution / min(h, w))
    out = {}
    for scaling in scalings:
        m = compute_tapvid3d_metrics(
            gt_occluded=np.logical_not(sample["visibility"]),
            gt_tracks=sample["tracks_xyz"],
            pred_occluded=np.logical_not(pred_visibility),
            pred_tracks=pred_tracks_xyz,
            intrinsics_params=intr,
            scaling=scaling,
            # [t, y, x] with a leading batch axis: the official code adds one to the
            # tracks ('() n t') but not to the queries, and per_trajectory fails without it
            query_points=sample["queries_xyt"][None, :, ::-1],
            order="t n",
        )
        out.update({f"{scaling}/{k}": float(np.asarray(v).mean()) for k, v in m.items()})
    return out
