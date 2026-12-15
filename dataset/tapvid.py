"""TAP-Vid (2D) loader for the pickle-based splits: DAVIS and RGB-Stacking.

Same conventions as the official tapnet code
(tapnet/tapvid/evaluation_datasets.py):
  - videos resized to 256x256 (the evaluation resolution of the paper);
  - query_points are [t, y, x] in pixels of the 256x256 video;
  - target_points are [x, y] in pixels; occluded is True when not visible.

Download (from the tapnet TAP-Vid README):
  wget https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip
  unzip tapvid_davis.zip -d data/   ->  data/tapvid_davis/tapvid_davis.pkl
"""

from __future__ import annotations

import pickle
from typing import Iterator, Sequence

import cv2
import numpy as np


def resize_video(video: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Resize a uint8 video [T, H, W, 3] to hw = (height, width)."""
    h, w = hw
    if video.shape[1:3] == (h, w):
        return video
    interp = cv2.INTER_AREA if video.shape[1] > h else cv2.INTER_LINEAR
    return np.stack([cv2.resize(f, (w, h), interpolation=interp) for f in video])


def sample_queries_first(occluded: np.ndarray, points: np.ndarray):
    """'first' mode: one query per track, at its first visible frame.

    Port of tapnet's sample_queries_first. Tracks never visible are dropped.
    Returns (query_points [N,3] as [t,y,x], points [N,T,2], occluded [N,T]).
    """
    valid = np.sum(~occluded, axis=1) > 0
    points, occluded = points[valid], occluded[valid]
    queries = []
    for i in range(points.shape[0]):
        t = np.where(~occluded[i])[0][0]
        queries.append([t, points[i, t, 1], points[i, t, 0]])
    return np.asarray(queries, dtype=np.float32), points, occluded


def sample_queries_strided(occluded: np.ndarray, points: np.ndarray, stride: int = 5):
    """'strided' mode: a query every `stride` frames for every track visible there.

    Port of tapnet's sample_queries_strided. A track can generate several queries.
    """
    queries, tracks, occs = [], [], []
    for t in range(0, occluded.shape[1], stride):
        mask = ~occluded[:, t]
        q = np.stack([np.full(occluded.shape[0], t), points[:, t, 1], points[:, t, 0]], axis=-1)
        queries.append(q[mask])
        tracks.append(points[mask])
        occs.append(occluded[mask])
    return (
        np.concatenate(queries).astype(np.float32),
        np.concatenate(tracks),
        np.concatenate(occs),
    )


class TapVidDataset:
    """Iterates over the videos of a TAP-Vid pickle (DAVIS or RGB-Stacking).

    Each item is a dict with:
      name          video name (pickle key)
      video         uint8 [T, 256, 256, 3]
      query_points  float32 [N, 3]  ([t, y, x], pixels at 256x256)
      target_points float32 [N, T, 2]  ([x, y], pixels at 256x256)
      occluded      bool [N, T]
    """

    def __init__(
        self,
        pkl_path: str,
        query_mode: str = "first",
        resolution: tuple[int, int] = (256, 256),
        video_names: Sequence[str] | None = None,
        max_frames: int = 0,
    ):
        if query_mode not in ("first", "strided"):
            raise ValueError(f"Unknown query mode {query_mode}")
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        # RGB-Stacking is stored as a list, DAVIS as a dict keyed by video name.
        if isinstance(data, list):
            data = {f"rgb_stacking_{i:02d}": v for i, v in enumerate(data)}
        self.data = data
        self.query_mode = query_mode
        self.resolution = resolution
        self.max_frames = max_frames  # >0: keep only the first frames (exploration only)
        self.names = list(video_names) if video_names is not None else sorted(data.keys())
        missing = [n for n in self.names if n not in data]
        if missing:
            raise KeyError(f"Videos not in the pickle: {missing}")

    def __len__(self) -> int:
        return len(self.names)

    def raw(self, name: str) -> dict:
        """GT at 256x256 before query sampling (used for subset statistics)."""
        item = self.data[name]
        n = self.max_frames if self.max_frames > 0 else None
        video = resize_video(np.asarray(item["video"])[:n], self.resolution)
        h, w = self.resolution
        points = np.asarray(item["points"], dtype=np.float32)[:, :n] * np.array([w, h], dtype=np.float32)
        occluded = np.asarray(item["occluded"], dtype=bool)[:, :n]
        return {"name": name, "video": video, "points": points, "occluded": occluded}

    def __getitem__(self, idx: int) -> dict:
        raw = self.raw(self.names[idx])
        if self.query_mode == "first":
            q, pts, occ = sample_queries_first(raw["occluded"], raw["points"])
        else:
            q, pts, occ = sample_queries_strided(raw["occluded"], raw["points"])
        return {
            "name": raw["name"],
            "video": raw["video"],
            "query_points": q,
            "target_points": pts,
            "occluded": occ,
        }

    def __iter__(self) -> Iterator[dict]:
        for i in range(len(self)):
            yield self[i]
