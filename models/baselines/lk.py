"""Pyramidal Lucas-Kanade baseline (OpenCV), frame to frame from each query frame.

Parameters as in the group's first 2D analysis: window 21x21, 3 pyramid levels,
30 iterations / eps 0.01. A point whose flow fails keeps its last position; positions
are clipped to the image. LK has no occlusion model: every point is predicted visible.
"""

from __future__ import annotations

import cv2
import numpy as np


class LKTracker:
    def __init__(self, win_size: int = 21, max_level: int = 3, iters: int = 30, eps: float = 0.01):
        self.params = dict(
            winSize=(win_size, win_size), maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps),
        )

    def track2d(self, video: np.ndarray, query_points: np.ndarray, **_) -> tuple[np.ndarray, np.ndarray]:
        T, H, W = video.shape[:3]
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in video]
        q_t = np.round(query_points[:, 0]).astype(int)
        q_xy = query_points[:, [2, 1]].astype(np.float32)
        tracks = np.repeat(q_xy[:, None], T, axis=1)  # frames before the query keep the query position
        for t0 in np.unique(q_t):
            sel = np.where(q_t == t0)[0]
            cur = q_xy[sel].reshape(-1, 1, 2).copy()
            for t in range(t0 + 1, T):
                nxt, status, _ = cv2.calcOpticalFlowPyrLK(grays[t - 1], grays[t], cur, None, **self.params)
                ok = status.flatten() == 1
                cur[ok] = nxt[ok]
                cur[:, 0, 0] = np.clip(cur[:, 0, 0], 0, W - 1)
                cur[:, 0, 1] = np.clip(cur[:, 0, 1], 0, H - 1)
                tracks[sel, t] = cur[:, 0]
        return tracks, np.zeros(tracks.shape[:2], dtype=bool)
