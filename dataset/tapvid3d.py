"""TAPVid-3D loader.

The npz files are not downloaded directly: they are generated with the tapnet
scripts (tapnet/tapvid3d/README.md), for example only the minival split:
  python3 -m tapnet.tapvid3d.annotation_generation.generate_pstudio --output_dir=data/tapvid3d/pstudio/ --split=minival
  python3 -m tapnet.tapvid3d.annotation_generation.generate_drivetrack --output_dir=data/tapvid3d/drivetrack/ --split=minival
  python3 -m tapnet.tapvid3d.annotation_generation.generate_adt --output_dir=data/tapvid3d/adt/ --split=minival
  (ADT also needs the Aria licence + aria_dataset_downloader, see the tapnet README)
Expected layout: <root>/{adt,drivetrack,pstudio}/*.npz

npz keys (official format):
  images_jpeg_bytes [T]       JPEG-encoded frames
  queries_xyt       [N, 3]    (x, y, t), pixels of the original video
  tracks_XYZ        [T, N, 3] metres, camera frame of each frame t
  visibility        [T, N]    bool
  fx_fy_cx_cy       [4]       intrinsics of the original resolution
  extrinsics_w2c    [T, 4, 4] only ADT and DriveTrack
"""

from __future__ import annotations

import glob
import os
from typing import Iterator, Sequence

import cv2
import numpy as np

SOURCES = ("adt", "drivetrack", "pstudio")


def decode_jpeg_frames(jpeg_bytes: np.ndarray) -> np.ndarray:
    frames = []
    for b in jpeg_bytes:
        bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def load_npz(path: str, decode_video: bool = True) -> dict:
    with np.load(path, allow_pickle=True) as z:
        out = {
            "name": os.path.splitext(os.path.basename(path))[0],
            "source": os.path.basename(os.path.dirname(path)),
            "path": path,
            "queries_xyt": np.asarray(z["queries_xyt"], dtype=np.float32),
            "tracks_xyz": np.asarray(z["tracks_XYZ"], dtype=np.float32),
            "visibility": np.asarray(z["visibility"], dtype=bool),
            "intrinsics": np.asarray(z["fx_fy_cx_cy"], dtype=np.float32),
            "extrinsics_w2c": np.asarray(z["extrinsics_w2c"]) if "extrinsics_w2c" in z.files else None,
        }
        jpegs = z["images_jpeg_bytes"]
        if decode_video:
            out["video"] = decode_jpeg_frames(jpegs)
        else:
            first = cv2.imdecode(np.frombuffer(jpegs[0], np.uint8), cv2.IMREAD_COLOR)
            out["hw"] = first.shape[:2]
            out["num_frames"] = len(jpegs)
    if "video" in out:
        out["hw"] = out["video"].shape[1:3]
        out["num_frames"] = out["video"].shape[0]
    return out


class TapVid3DDataset:
    """Iterates over TAPVid-3D npz files.

    `files` may be a list of file names (with or without .npz), e.g. a subset
    selected with utils/subset_stats.py; otherwise all files of the sources.
    """

    def __init__(
        self,
        root: str,
        sources: Sequence[str] = SOURCES,
        files: Sequence[str] | None = None,
        decode_video: bool = True,
    ):
        self.decode_video = decode_video
        all_paths = {}
        for s in sources:
            for p in sorted(glob.glob(os.path.join(root, s, "*.npz"))):
                all_paths[os.path.splitext(os.path.basename(p))[0]] = p
        if files is None:
            self.paths = list(all_paths.values())
        else:
            names = [os.path.splitext(os.path.basename(f))[0] for f in files]
            missing = [n for n in names if n not in all_paths]
            if missing:
                raise KeyError(f"npz files not found under {root}: {missing}")
            self.paths = [all_paths[n] for n in names]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        return load_npz(self.paths[idx], decode_video=self.decode_video)

    def __iter__(self) -> Iterator[dict]:
        for i in range(len(self)):
            yield self[i]
