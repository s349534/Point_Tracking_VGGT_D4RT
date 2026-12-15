"""VGGT (facebookresearch/vggt) as a 2D and 3D point tracker.

Model facts this wrapper is built around (see VGGT.md):
  - the track head tracks query points given in the FIRST frame of the input
    sequence, in pixels of the preprocessed image (sides multiple of 14, long side 518);
  - memory grows with the number of frames (~40 GB for 200 frames), so long videos
    are processed in windows of `max_frames` frames chained through one shared frame:
    the last predicted position becomes the query of the next window;
  - queries on frame t > 0: the sequence is reordered so that frame t comes first
    (forward: t, t+1, ..., T-1; backward: t, t-1, ..., 0);
  - depth and cameras are up to scale and each forward pass has its own scale:
    windows are rescaled to each other with the median depth ratio on the shared frame.

2D: track head output. 3D (adaptation, project step 3.4): 2D track + VGGT depth
sampled at the tracked pixel + VGGT intrinsics -> unprojected into the camera frame
of each frame, which is the frame TAPVid-3D uses for its ground truth.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _to_model_px(xy: np.ndarray, src_hw, dst_hw) -> np.ndarray:
    """Pixel coords between two grids, corner-aligned like tapnet's convert_grid_coordinates."""
    sx = dst_hw[1] / src_hw[1]
    sy = dst_hw[0] / src_hw[0]
    out = xy.astype(np.float32).copy()
    out[..., 0] = (out[..., 0] + 0.5) * sx - 0.5
    out[..., 1] = (out[..., 1] + 0.5) * sy - 0.5
    return out


def _bilinear(depth: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Sample depth [S,H,W] at pixel coords xy [S,N,2] -> [S,N]."""
    S, H, W = depth.shape
    gx = xy[..., 0] / (W - 1) * 2 - 1
    gy = xy[..., 1] / (H - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[:, :, None, :]  # [S,N,1,2]
    out = F.grid_sample(depth[:, None], grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[:, 0, :, 0]


class VGGTTracker:
    def __init__(
        self,
        device: str = "cuda",
        model_id: str = "facebook/VGGT-1B",
        max_frames: int = 32,
        vis_thresh: float = 0.5,
        query_chunk: int = 512,
        target_size: int = 518,
    ):
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self._pose_to_intri = pose_encoding_to_extri_intri
        self.device = torch.device(device)
        self.model = VGGT.from_pretrained(model_id).to(self.device).eval()
        major = torch.cuda.get_device_capability()[0] if self.device.type == "cuda" else 0
        self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        self.max_frames = max(2, int(max_frames))
        self.vis_thresh = vis_thresh
        self.query_chunk = query_chunk
        self.target_size = target_size

    # ------------------------------------------------------------------ helpers
    def _model_hw(self, h: int, w: int) -> tuple[int, int]:
        s = self.target_size / max(h, w)
        return max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)

    def _prepare(self, video: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        """uint8 [T,H,W,3] -> uint8 tensor [T,3,h,w] on CPU at the model resolution."""
        hw = self._model_hw(*video.shape[1:3])
        t = torch.from_numpy(video).permute(0, 3, 1, 2)
        frames = []
        for i in range(0, t.shape[0], 32):
            x = t[i:i + 32].float()
            x = F.interpolate(x, size=hw, mode="bilinear", align_corners=False, antialias=True)
            frames.append(x.round().clamp(0, 255).to(torch.uint8))
        return torch.cat(frames), hw

    @torch.no_grad()
    def _run_window(self, frames_u8: torch.Tensor, query_xy: np.ndarray, need_depth: bool):
        """One VGGT pass. frames [S,3,h,w] uint8, queries [N,2] (model px) in frame 0."""
        images = frames_u8.to(self.device).float().div_(255.0)[None]  # [1,S,3,h,w]
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
            tokens, ps_idx = self.model.aggregator(images)
        q_all = torch.from_numpy(query_xy).float().to(self.device)
        tracks, vis = [], []
        with torch.autocast("cuda", enabled=False):  # heads in fp32, as in VGGT.forward
            for i in range(0, q_all.shape[0], self.query_chunk):
                tl, v, _ = self.model.track_head(
                    tokens, images=images, patch_start_idx=ps_idx, query_points=q_all[None, i:i + self.query_chunk]
                )
                tracks.append(tl[-1][0].float())  # [S,n,2]
                vis.append(v[0].float())          # [S,n]
            out = {"xy": torch.cat(tracks, 1), "vis": torch.cat(vis, 1)}
            if need_depth:
                depth, _ = self.model.depth_head(tokens, images=images, patch_start_idx=ps_idx)
                pose_enc = self.model.camera_head(tokens)[-1]
                _, intr = self._pose_to_intri(pose_enc, images.shape[-2:])
                out["depth"] = depth[0, ..., 0].float()  # [S,h,w]
                out["intr"] = intr[0].float()            # [S,3,3]
        del tokens
        return out

    def _sweep(self, frames: torch.Tensor, order: list[int], query_xy: np.ndarray,
               need_depth: bool, depth_ref: dict):
        """Track queries (placed on frame order[0]) along `order`, window by window.

        Returns xy [L,N,2], vis [L,N] and, if need_depth, xyz [L,N,3] (camera frame of
        each frame, depth rescaled to the shared reference depth_ref)."""
        L, N = len(order), query_xy.shape[0]
        xy_out = np.zeros((L, N, 2), np.float32)
        vis_out = np.zeros((L, N), np.float32)
        xyz_out = np.zeros((L, N, 3), np.float32) if need_depth else None
        pos, cur = 0, query_xy
        while True:
            idx = order[pos:pos + self.max_frames]
            o = self._run_window(frames[idx], cur, need_depth)
            xy_out[pos:pos + len(idx)] = o["xy"].cpu().numpy()
            vis_out[pos:pos + len(idx)] = o["vis"].cpu().numpy()
            if need_depth:
                d = o["depth"]
                ref = depth_ref.get(idx[0])
                if ref is not None:  # align this window's scale to what is already stored
                    ref = ref.to(self.device, torch.float32)
                    ok = (ref > 0) & (d[0] > 0)
                    if ok.any():
                        d = d * torch.median(ref[ok] / d[0][ok])
                for j, f in enumerate(idx):
                    if f not in depth_ref:
                        depth_ref[f] = d[j].float().cpu()  # float32: fp16 drifts over many chained windows
                z = _bilinear(d, o["xy"])  # [S,N]
                K = o["intr"]
                fx, fy = K[:, 0, 0, None], K[:, 1, 1, None]
                cx, cy = K[:, 0, 2, None], K[:, 1, 2, None]
                X = (o["xy"][..., 0] - cx) / fx * z
                Y = (o["xy"][..., 1] - cy) / fy * z
                xyz_out[pos:pos + len(idx)] = torch.stack([X, Y, z], -1).cpu().numpy()
            if pos + len(idx) >= L:
                break
            pos += len(idx) - 1  # the last frame of this window is the first of the next
            cur = xy_out[pos]
        return xy_out, vis_out, xyz_out

    def _track(self, video: np.ndarray, q_t: np.ndarray, q_xy: np.ndarray,
               backward: bool, need_depth: bool):
        T, H, W = video.shape[:3]
        frames, hw = self._prepare(video)
        q_xy_m = _to_model_px(q_xy, (H, W), hw)
        N = q_xy.shape[0]
        xy = np.repeat(q_xy_m[:, None], T, axis=1)  # frames never reached keep the query position
        vis = np.zeros((N, T), np.float32)
        xyz = np.full((N, T, 3), np.nan, np.float32) if need_depth else None
        depth_ref: dict = {}
        for t in np.unique(q_t):
            sel = np.where(q_t == t)[0]
            orders = [list(range(t, T))]
            if backward and t > 0:
                orders.append(list(range(t, -1, -1)))
            for order in orders:
                if len(order) < 2:
                    continue
                o_xy, o_vis, o_xyz = self._sweep(frames, order, q_xy_m[sel], need_depth, depth_ref)
                xy[sel[:, None], np.array(order)[None]] = o_xy.transpose(1, 0, 2)
                vis[sel[:, None], np.array(order)[None]] = o_vis.T
                if need_depth:
                    xyz[sel[:, None], np.array(order)[None]] = o_xyz.transpose(1, 0, 2)
            vis[sel, t] = 1.0  # the query point is visible on its query frame by definition
        xy_px = _to_model_px(xy, hw, (H, W))
        return xy_px, vis > self.vis_thresh, xyz

    # --------------------------------------------------------------- public API
    def track2d(self, video: np.ndarray, query_points: np.ndarray, backward: bool = False):
        """TAP-Vid convention. video uint8 [T,H,W,3]; query_points [N,3] as [t,y,x] px.

        backward=False is enough for query_mode='first' (frames before the query are
        not evaluated); use True for 'strided'.
        Returns tracks [N,T,2] ([x,y] px of the input video) and occluded [N,T]."""
        q_t = np.round(query_points[:, 0]).astype(int)
        q_xy = query_points[:, [2, 1]]
        tracks, visible, _ = self._track(video, q_t, q_xy, backward=backward, need_depth=False)
        return tracks, ~visible

    def track3d(self, video: np.ndarray, queries_xyt: np.ndarray):
        """TAPVid-3D convention. queries_xyt [N,3] as (x, y, t) px of the original video.

        Returns tracks_xyz [T,N,3] (camera frame of each frame, VGGT scale: TAPVid-3D
        median scaling handles the global factor), visibility [T,N] and tracks_2d [T,N,2]."""
        q_t = np.round(queries_xyt[:, 2]).astype(int)
        tracks, visible, xyz = self._track(video, q_t, queries_xyt[:, :2], backward=True, need_depth=True)
        return xyz.transpose(1, 0, 2), visible.T, tracks.transpose(1, 0, 2)
