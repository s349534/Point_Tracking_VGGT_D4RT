"""Qualitative plots: ground truth vs prediction on a few frames (project Q2, Q5, Q9)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_tracks_2d(video, gt_tracks, gt_occluded, pred_tracks, pred_occluded, frames=None,
                   max_points=20, title="", save=None):
    """video [T,H,W,3]; tracks [N,T,2] (x,y px); occluded [N,T].

    Circles = ground truth (only where visible), crosses = prediction (only where predicted
    visible), a line joins them so the error is visible. Same colour = same track."""
    T = video.shape[0]
    frames = frames if frames is not None else np.linspace(0, T - 1, 4).astype(int)
    idx = np.linspace(0, gt_tracks.shape[0] - 1, min(max_points, gt_tracks.shape[0])).astype(int)
    colors = plt.cm.hsv(np.linspace(0, 1, len(idx), endpoint=False))
    fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 4.3))
    for ax, t in zip(np.atleast_1d(axes), frames):
        ax.imshow(video[t]); ax.set_title(f"frame {t}"); ax.axis("off")
        for c, i in zip(colors, idx):
            g, p = gt_tracks[i, t], pred_tracks[i, t]
            if not gt_occluded[i, t]:
                ax.scatter(*g, s=40, facecolors="none", edgecolors=[c], linewidths=1.5)
            if not pred_occluded[i, t]:
                ax.scatter(*p, s=40, marker="x", c=[c])
            if not gt_occluded[i, t] and not pred_occluded[i, t]:
                ax.plot([g[0], p[0]], [g[1], p[1]], c=c, lw=0.8)
    fig.suptitle(title + "   (o = GT, x = prediction)")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120, bbox_inches="tight")
    return fig


def plot_tracks_3d(gt_xyz, gt_vis, pred_xyz, pred_vis, max_points=15, title="", save=None):
    """gt/pred [T,N,3] in camera coordinates; pred is rescaled with the TAPVid-3D median rule."""
    both = gt_vis & pred_vis
    s = np.nanmedian(np.linalg.norm(gt_xyz[both], axis=-1)) / np.nanmedian(np.linalg.norm(pred_xyz[both], axis=-1))
    pred = pred_xyz * s
    idx = np.linspace(0, gt_xyz.shape[1] - 1, min(max_points, gt_xyz.shape[1])).astype(int)
    colors = plt.cm.hsv(np.linspace(0, 1, len(idx), endpoint=False))
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    for c, i in zip(colors, idx):
        g = np.where(gt_vis[:, i, None], gt_xyz[:, i], np.nan)
        p = np.where(pred_vis[:, i, None], pred[:, i], np.nan)
        ax.plot(g[:, 0], g[:, 2], -g[:, 1], c=c, lw=2)
        ax.plot(p[:, 0], p[:, 2], -p[:, 1], c=c, lw=1, ls="--")
    ax.set_xlabel("x"); ax.set_ylabel("z (depth)"); ax.set_zlabel("-y")
    ax.set_title(title + f"\nsolid = GT, dashed = prediction (median scale x{s:.2f})")
    if save:
        fig.savefig(save, dpi=120, bbox_inches="tight")
    return fig


def plot_methods_2d(video, gt_tracks, gt_occluded, preds: dict, frames=None, max_points=12, title="", save=None):
    """One row per method, same frames and tracks: qualitative comparison (Q5).

    preds: {method: (tracks [N,T,2], occluded [N,T])}, all at the resolution of `video`.
    Circles = GT where visible, crosses = prediction where predicted visible."""
    T = video.shape[0]
    frames = frames if frames is not None else np.linspace(0, T - 1, 5).astype(int)
    idx = np.linspace(0, gt_tracks.shape[0] - 1, min(max_points, gt_tracks.shape[0])).astype(int)
    colors = plt.cm.hsv(np.linspace(0, 1, len(idx), endpoint=False))
    fig, axes = plt.subplots(len(preds), len(frames), figsize=(3 * len(frames), 3.1 * len(preds)), squeeze=False)
    for r, (method, (tracks, occ)) in enumerate(preds.items()):
        for c, t in enumerate(frames):
            ax = axes[r, c]
            ax.imshow(video[t]); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"frame {t}")
            if c == 0:
                ax.set_ylabel(method, fontsize=11)
            for col, i in zip(colors, idx):
                g, p = gt_tracks[i, t], tracks[i, t]
                if not gt_occluded[i, t]:
                    ax.scatter(*g, s=30, facecolors="none", edgecolors=[col], linewidths=1.3)
                if not occ[i, t]:
                    ax.scatter(*p, s=30, marker="x", c=[col])
                if not gt_occluded[i, t] and not occ[i, t]:
                    ax.plot([g[0], p[0]], [g[1], p[1]], c=col, lw=0.8)
    fig.tight_layout()
    fig.suptitle(title + "   (o = GT, x = prediction)", y=1.01)
    if save:
        fig.savefig(save, dpi=120, bbox_inches="tight")
    return fig
