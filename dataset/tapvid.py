"""TAP-Vid (2D) loader for the pickle-based splits: DAVIS and RGB-Stacking.

Same conventions as the official tapnet code
(tapnet/tapvid/evaluation_datasets.py):
  - ground truth and metrics at 256x256 (the evaluation resolution of the paper);
  - query_points are [t, y, x] in pixels of the 256x256 grid;
  - target_points are [x, y] in pixels; occluded is True when not visible.

Video ids are "<SOURCE>/<key>": "DAVIS/parkour", "RGB/seq_07" (RGB-Stacking is a list
in its pickle, so its videos are named seq_00 ... seq_49), so several pickles can be
evaluated together.

Protocol options (all logged by eval.py in the CSV):
  query_mode  "first"   official: one query per track, at its first visible frame
              "strided" official: a query every 5 frames
              "frame0"  only the tracks visible in frame 0, queried at frame 0
  num_frames  >0: keep num_frames frames sampled uniformly (np.linspace), e.g. 25
  keep_original  also return the (sampled) frames at their original resolution,
                 which models can use as input (predictions are mapped back to 256).

Download (from the tapnet TAP-Vid README):
  wget https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip         -> tapvid_davis/tapvid_davis.pkl
  wget https://storage.googleapis.com/dm-tapnet/tapvid_rgb_stacking.zip  -> tapvid_rgb_stacking/tapvid_rgb_stacking.pkl
"""

from __future__ import annotations

import gc
import os
import pickle
from typing import Iterator, Sequence

import cv2
import numpy as np

QUERY_MODES = ("first", "strided", "frame0")


def resize_video(video: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Resize a uint8 video [T, H, W, 3] to hw = (height, width)."""
    h, w = hw
    if video.shape[1:3] == (h, w):
        return video
    interp = cv2.INTER_AREA if video.shape[1] > h else cv2.INTER_LINEAR
    return np.stack([cv2.resize(f, (w, h), interpolation=interp) for f in video])


def convert_xy(xy: np.ndarray, src_hw, dst_hw) -> np.ndarray:
    """[..., 2] (x, y) pixel coords from a src_hw grid to a dst_hw grid (corner-aligned,
    as tapnet's convert_grid_coordinates)."""
    out = np.asarray(xy, dtype=np.float32).copy()
    out[..., 0] = (out[..., 0] + 0.5) * (dst_hw[1] / src_hw[1]) - 0.5
    out[..., 1] = (out[..., 1] + 0.5) * (dst_hw[0] / src_hw[0]) - 0.5
    return out


def source_prefix(pkl_path: str) -> str:
    base = os.path.basename(pkl_path).lower()
    for key, prefix in (("davis", "DAVIS"), ("rgb_stacking", "RGB"), ("kinetics", "KINETICS")):
        if key in base:
            return prefix
    return os.path.splitext(os.path.basename(pkl_path))[0]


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
    return np.asarray(queries, dtype=np.float32).reshape(-1, 3), points, occluded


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


def sample_queries_frame0(occluded: np.ndarray, points: np.ndarray):
    """'frame0' mode: only the tracks visible in frame 0, all queried at frame 0."""
    keep = ~occluded[:, 0]
    points, occluded = points[keep], occluded[keep]
    q = np.stack([np.zeros(len(points)), points[:, 0, 1], points[:, 0, 0]], axis=-1)
    return q.astype(np.float32).reshape(-1, 3), points, occluded


class TapVidDataset:
    """Iterates over the videos of one or more TAP-Vid pickles (DAVIS, RGB-Stacking).

    Each item is a dict with:
      name          video id, e.g. "DAVIS/parkour"
      video         uint8 [T, 256, 256, 3]
      video_orig    uint8 [T, H, W, 3] original resolution (only if keep_original)
      query_points  float32 [N, 3]  ([t, y, x], pixels at 256x256)
      target_points float32 [N, T, 2]  ([x, y], pixels at 256x256)
      occluded      bool [N, T]
    """

    def __init__(
        self,
        pkl_path: str | Sequence[str],
        query_mode: str = "first",
        resolution: tuple[int, int] = (256, 256),
        video_names: Sequence[str] | None = None,
        max_frames: int = 0,
        num_frames: int = 0,
        keep_original: bool = False,
    ):
        if query_mode not in QUERY_MODES:
            raise ValueError(f"Unknown query mode {query_mode}")
        paths = [pkl_path] if isinstance(pkl_path, str) else list(pkl_path)
        self.query_mode = query_mode
        self.resolution = resolution
        self.max_frames = max_frames  # >0: keep only the first frames (exploration only)
        self.num_frames = num_frames  # >0: uniform temporal sampling
        self.keep_original = keep_original
        wanted = set(video_names) if video_names is not None else None
        # RAM (Colab has ~12 GB): the pickles are loaded one at a time and only the requested
        # videos and the sampled frames are kept (a copy), then the full pickle is freed.
        # DAVIS at full resolution + RGB-Stacking with all frames would take several GB.
        self.data = {}
        for p in paths:
            with open(p, "rb") as f:
                data = pickle.load(f)
            # RGB-Stacking is stored as a list, DAVIS as a dict keyed by video name.
            if isinstance(data, list):
                data = {f"seq_{i:02d}": v for i, v in enumerate(data)}
            prefix = source_prefix(p)
            for k in list(data.keys()):
                name = f"{prefix}/{k}"
                item = data.pop(k)
                if wanted is None or name in wanted:
                    self.data[name] = self._sample(item)
                del item
            del data
            gc.collect()
        self.names = list(video_names) if video_names is not None else sorted(self.data.keys())
        missing = [n for n in self.names if n not in self.data]
        if missing:
            raise KeyError(f"Videos not in the pickle(s): {missing}")

    def _sample(self, item: dict) -> dict:
        """Keep only the frames of the protocol (copied, so the full video can be freed)."""
        video = np.asarray(item["video"])
        idx = self.frame_indices(video.shape[0])
        full = len(idx) == video.shape[0]
        return {
            "video": video if full else np.ascontiguousarray(video[idx]),
            "points": np.asarray(item["points"], dtype=np.float32)[:, idx].copy(),
            "occluded": np.asarray(item["occluded"], dtype=bool)[:, idx].copy(),
            "frame_indices": idx,
        }

    def __len__(self) -> int:
        return len(self.names)

    def frame_indices(self, T: int) -> np.ndarray:
        idx = np.arange(T if self.max_frames <= 0 else min(T, self.max_frames))
        if self.num_frames > 0:
            idx = idx[np.linspace(0, len(idx) - 1, self.num_frames, dtype=int)]
        return idx

    def raw(self, name: str) -> dict:
        """GT at 256x256 before query sampling (used for subset statistics)."""
        item = self.data[name]  # frames already sampled in __init__
        video = item["video"]
        h, w = self.resolution
        points = item["points"] * np.array([w, h], dtype=np.float32)
        out = {"name": name, "video": resize_video(video, self.resolution), "points": points,
               "occluded": item["occluded"].copy(), "frame_indices": item["frame_indices"]}
        if self.keep_original:
            out["video_orig"] = video
        return out

    def __getitem__(self, idx: int) -> dict:
        raw = self.raw(self.names[idx])
        sampler = {"first": sample_queries_first, "strided": sample_queries_strided,
                   "frame0": sample_queries_frame0}[self.query_mode]
        q, pts, occ = sampler(raw["occluded"], raw["points"])
        out = {
            "name": raw["name"],
            "video": raw["video"],
            "query_points": q,
            "target_points": pts,
            "occluded": occ,
        }
        if self.keep_original:
            out["video_orig"] = raw["video_orig"]
        return out

    def __iter__(self) -> Iterator[dict]:
        for i in range(len(self)):
            yield self[i]
