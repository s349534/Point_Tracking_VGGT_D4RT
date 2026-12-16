"""CoTracker3 (offline) baseline, loaded with torch.hub from facebookresearch/co-tracker.

The offline model sees the whole clip at once, accepts queries on any frame
(format [t, x, y] in pixels of the input video) and tracks them forward and backward.
It predicts visibility, so it is the only baseline with a real occlusion accuracy.
"""

from __future__ import annotations

import numpy as np
import torch


class CoTracker3:
    def __init__(self, device: str = "cuda", vis_thresh: float = 0.5, query_chunk: int = 2048):
        self.device = torch.device(device)
        self.vis_thresh = vis_thresh
        self.query_chunk = query_chunk
        self.model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(self.device).eval()

    @torch.no_grad()
    def track2d(self, video: np.ndarray, query_points: np.ndarray, **_) -> tuple[np.ndarray, np.ndarray]:
        vid = torch.from_numpy(video).permute(0, 3, 1, 2).float()[None].to(self.device)  # [1,T,3,H,W], 0..255
        q = torch.from_numpy(query_points[:, [0, 2, 1]].astype(np.float32)).to(self.device)  # [t, x, y]
        tracks, vis = [], []
        for i in range(0, q.shape[0], self.query_chunk):
            tr, v = self.model(vid, queries=q[None, i:i + self.query_chunk])  # [1,T,n,2], [1,T,n]
            tracks.append(tr[0].float().cpu())
            vis.append(v[0].float().cpu())
        tracks = torch.cat(tracks, 1).permute(1, 0, 2).numpy()  # [N,T,2]
        vis = torch.cat(vis, 1).T.numpy()                      # [N,T]
        return tracks, vis < self.vis_thresh
