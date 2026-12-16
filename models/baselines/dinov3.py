"""DINOv3 feature-matching baselines (+ Lucas-Kanade), on the 256x256 TAP-Vid grid.

Same design as the group's first 2D analysis:
  features  DINOv3 ViT-S/16 patch tokens of each frame resized to 512x512 (32x32 patches),
            bilinearly upsampled to 256x256 and L2-normalised;
  reference feature of a track = feature sampled at its query point (query frame);
  matching  = argmax of the cosine similarity over the frame, globally or in a disc.

Variants (frames after the query frame; before it the query position is kept):
  "DINOv3-Sim"       global argmax with the reference feature
  "DINOv3-Proto"     global argmax with a prototype, updated with the feature found:
                     proto = normalize(0.8 proto + 0.2 feature)
  "LK+DINOv3"        argmax in a disc of radius 16 px around the Lucas-Kanade prediction
  "DINOv3+ConstVel"  first frame global, then a disc of radius 20 px around the
                     constant-velocity prediction p_{t-1} + (p_{t-1} - p_{t-2})
  "LK"               the Lucas-Kanade tracks themselves (models/baselines/lk.py)
None of them predicts occlusion: every point is predicted visible.

Difference from the first implementation (same results): features are kept at 32x32 and
upsampled one frame at a time, so long videos fit in GPU memory, and queries may lie on
any frame (TAP-Vid "first" / "strided" query modes).

DINOv3 weights are gated on Hugging Face: accept the licence on the model page and set
HF_TOKEN (on Colab: a secret named HF_TOKEN).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from dataset.tapvid import convert_xy
from models.baselines.lk import LKTracker

GRID = 256
VARIANTS = ("LK", "DINOv3-Sim", "DINOv3-Proto", "LK+DINOv3", "DINOv3+ConstVel")


def _sample(fmap: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """fmap [D,256,256], xy [N,2] (256 grid) -> L2-normalised features [N,D]."""
    grid = (xy / ((GRID - 1) / 2.0) - 1.0).view(1, -1, 1, 2)
    out = F.grid_sample(fmap[None], grid, mode="bilinear", align_corners=True)
    return F.normalize(out[0, :, :, 0].T, dim=-1)


def _argmax(sim: torch.Tensor, center: torch.Tensor | None = None, radius: float | None = None) -> torch.Tensor:
    """sim [N,256*256] -> best (x, y) [N,2]; optionally only inside a disc."""
    if center is not None:
        yy, xx = torch.meshgrid(torch.arange(GRID, device=sim.device), torch.arange(GRID, device=sim.device),
                                indexing="ij")
        d2 = (xx.reshape(1, -1) - center[:, 0:1]) ** 2 + (yy.reshape(1, -1) - center[:, 1:2]) ** 2
        sim = sim.masked_fill(d2 > radius ** 2, -1e9)
    idx = sim.argmax(dim=-1)
    return torch.stack([(idx % GRID).float(), (idx // GRID).float()], dim=-1)


class DINOv3Tracker:
    def __init__(self, device: str = "cuda", model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
                 input_size: int = 512, frame_chunk: int = 16, proto_alpha: float = 0.8,
                 lk_radius: float = 16.0, cv_radius: float = 20.0, query_chunk: int = 2048,
                 feature_fn: Callable[[np.ndarray], torch.Tensor] | None = None):
        self.device = torch.device(device)
        self.input_size, self.frame_chunk, self.query_chunk = input_size, frame_chunk, query_chunk
        self.alpha, self.lk_radius, self.cv_radius = proto_alpha, lk_radius, cv_radius
        self.lk = LKTracker()
        self.feature_fn = feature_fn  # tests: video -> [T,D,h,w]
        if feature_fn is None:
            from transformers import AutoImageProcessor, AutoModel
            self.processor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
            self.patch = self.model.config.patch_size
            self.num_prefix = 1 + getattr(self.model.config, "num_register_tokens", 0)  # CLS + registers

    @torch.no_grad()
    def _features(self, video: np.ndarray) -> torch.Tensor:
        """[T,D,32,32] patch features (not normalised, not upsampled)."""
        if self.feature_fn is not None:
            return self.feature_fn(video).to(self.device)
        g = self.input_size // self.patch
        out = []
        for i in range(0, len(video), self.frame_chunk):
            inputs = self.processor(images=list(video[i:i + self.frame_chunk]),
                                    size={"height": self.input_size, "width": self.input_size},
                                    do_center_crop=False, return_tensors="pt").to(self.device)
            tok = self.model(**inputs).last_hidden_state[:, self.num_prefix:, :]  # [t, g*g, D]
            out.append(tok.transpose(1, 2).reshape(tok.shape[0], -1, g, g).float())
        return torch.cat(out)

    @staticmethod
    def _dense(f_lr: torch.Tensor) -> torch.Tensor:
        """[D,h,w] -> [D,256,256] L2-normalised (as the first implementation)."""
        f = F.interpolate(f_lr[None], size=(GRID, GRID), mode="bilinear", align_corners=False)[0]
        return F.normalize(f, dim=0)

    @torch.no_grad()
    def track_all(self, video: np.ndarray, query_points: np.ndarray) -> dict:
        """All five variants. Returns {name: (tracks [N,T,2] px of video, occluded [N,T])}."""
        T, H, W = video.shape[:3]
        N = query_points.shape[0]
        q_t = np.round(query_points[:, 0]).astype(int)
        q256 = torch.from_numpy(convert_xy(query_points[:, [2, 1]], (H, W), (GRID, GRID))).to(self.device)
        lk_px, _ = self.lk.track2d(video, query_points)
        lk256 = torch.from_numpy(convert_xy(lk_px, (H, W), (GRID, GRID))).to(self.device)  # [N,T,2]

        feats = self._features(video)
        names = VARIANTS[1:]
        out = {k: q256[:, None].repeat(1, T, 1).clone() for k in names}
        ref = torch.zeros((N, feats.shape[1]), device=self.device)
        proto = torch.zeros_like(ref)
        qt = torch.from_numpy(q_t).to(self.device)
        for t in range(T):
            fm = self._dense(feats[t])
            flat = fm.reshape(fm.shape[0], -1)
            start = torch.where(qt == t)[0]
            if len(start):
                ref[start] = _sample(fm, q256[start])
                proto[start] = ref[start]
            act_all = torch.where(qt < t)[0]
            for c in range(0, len(act_all), self.query_chunk):
                act = act_all[c:c + self.query_chunk]
                sim = ref[act] @ flat                                       # [n, 256*256]
                out["DINOv3-Sim"][act, t] = _argmax(sim)
                out["LK+DINOv3"][act, t] = _argmax(sim, lk256[act, t], self.lk_radius)
                first = qt[act] == t - 1                                   # first frame after the query
                cv = torch.empty((len(act), 2), device=self.device)
                if first.any():
                    cv[first] = _argmax(sim[first])
                if (~first).any():
                    a = act[~first]
                    prev, prev2 = out["DINOv3+ConstVel"][a, t - 1], out["DINOv3+ConstVel"][a, t - 2]
                    center = torch.clamp(prev + (prev - prev2), 0.0, GRID - 1.0)
                    cv[~first] = _argmax(sim[~first], center, self.cv_radius)
                out["DINOv3+ConstVel"][act, t] = cv
                p = _argmax(proto[act] @ flat)
                out["DINOv3-Proto"][act, t] = p
                proto[act] = F.normalize(self.alpha * proto[act] + (1 - self.alpha) * _sample(fm, p), dim=-1)

        visible_all = np.zeros((N, T), dtype=bool)
        res = {"LK": (lk_px, visible_all.copy())}
        for k in names:
            res[k] = (convert_xy(out[k].cpu().numpy(), (GRID, GRID), (H, W)), visible_all.copy())
        return res

    def track2d(self, video: np.ndarray, query_points: np.ndarray, **_) -> dict:
        return self.track_all(video, query_points)
