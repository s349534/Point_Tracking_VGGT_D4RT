"""D4RT (OpenD4RT, github.com/Lijiaxin0111/Open-d4rt) as a 2D and 3D point tracker.

Uses the repository's own model, checkpoint loading and query decoding
(src.model.build_model, src.eval.tasks._encode_model_memory / _run_model_for_queries).

A query is (u, v, t_src, t_tgt, t_cam), with (u, v) normalised to [0, 1] by (W-1, H-1)
of the original video. For tracking we ask t_cam = t_tgt, i.e. the 3D point in the
camera frame of each target frame = the TAPVid-3D convention (`tracks_xyz_local`
in OpenD4RT). The 2D track is the model's uv_2d head (normalised, same convention).

Videos longer than the clip length (48 frames) are handled in one of two ways:
  mode="chain" (default): fixed windows of `clip` frames overlapping by 1 frame. Each
      window is encoded once and its memory cached. Forward pass: a query is decoded
      with its real (u, v, t_src) in the window containing t_src (all frames of that
      window, also those before t_src), then in later windows from the uv predicted on
      the shared frame. Backward pass: the same in reverse for earlier windows. The 3D
      scale of each window is aligned to the previous one with the median depth ratio
      of a 16x16 grid of depth queries on the shared frame.
      Cost: ~1 encoding per window, independent of the number of query frames.
  mode="anchor": the repository's own `_infer_tracks` (anchor clips that always
      contain the source frame). Reference behaviour, but it encodes about one clip per
      (target frame, source frame) pair: only practical for short videos or few query frames.
For videos with at most `clip` frames the two modes are the same single pass.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch


def slim_checkpoint(repo_dir: str, ckpt_dir: str, out_dir: str, half: bool = True) -> str:
    """Save only the model weights of an OpenD4RT checkpoint (the released file is ~14 GB).

    The output folder (opend4rt.ckpt + model.yaml) can be passed as ckpt_dir to D4RTTracker
    and is small enough to keep on Google Drive between Colab sessions."""
    import shutil
    if os.path.abspath(repo_dir) not in sys.path:
        sys.path.insert(0, os.path.abspath(repo_dir))
    from infer_track_3d import _unwrap_state_dict
    try:
        payload = torch.load(os.path.join(ckpt_dir, "opend4rt.ckpt"), map_location="cpu", mmap=True, weights_only=False)
    except RuntimeError:
        payload = torch.load(os.path.join(ckpt_dir, "opend4rt.ckpt"), map_location="cpu", weights_only=False)
    state = _unwrap_state_dict(payload)
    if half:
        state = {k: v.half() if torch.is_floating_point(v) else v for k, v in state.items()}
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "opend4rt.ckpt")
    torch.save({"state_dict": state}, out)
    shutil.copy(os.path.join(ckpt_dir, "model.yaml"), os.path.join(out_dir, "model.yaml"))
    print(f"[D4RT] saved {len(state)} tensors to {out} ({os.path.getsize(out) / 1e9:.2f} GB)")
    return out


class D4RTTracker:
    def __init__(
        self,
        repo_dir: str,
        ckpt_dir: str,
        device: str = "cuda",
        amp: bool = True,
        query_chunk: int = 4096,
        vis_thresh: float = 0.5,
        mode: str = "chain",
        grid: int = 16,
    ):
        repo_dir = os.path.abspath(repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from src.core import load_yaml_config
        from src.model import build_model
        from src.eval.tasks import _encode_model_memory, _model_clip_frames, _run_model_for_queries
        from infer_track_3d import _infer_tracks, _resize_video, _unwrap_state_dict

        self._encode = _encode_model_memory
        self._decode = _run_model_for_queries
        self._infer_tracks = _infer_tracks
        self._resize_video = _resize_video

        cfg = load_yaml_config(os.path.join(ckpt_dir, "model.yaml"))
        model = build_model(cfg["model"]).eval()
        # mmap avoids holding a second full copy of the checkpoint in Colab's CPU RAM
        ckpt = os.path.join(ckpt_dir, "opend4rt.ckpt")
        try:
            payload = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
        except RuntimeError:  # legacy (non-zip) checkpoint format: mmap not supported
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = _unwrap_state_dict(payload)
        if not state:
            raise RuntimeError("No model weights found in the checkpoint")
        res = model.load_state_dict(state, strict=False)
        print(f"[D4RT] missing keys: {len(res.missing_keys)}  unexpected keys: {len(res.unexpected_keys)}")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        del payload, state

        size = cfg.get_path("model.input.image_size", [256, 256])
        self.model_hw = (int(size[0]), int(size[1]))
        self.clip = _model_clip_frames(self.model)
        self.amp = amp and self.device.type == "cuda"
        major = torch.cuda.get_device_capability()[0] if self.device.type == "cuda" else 0
        self.amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        self.query_chunk = query_chunk
        self.vis_thresh = vis_thresh
        self.mode = mode
        self.grid = grid

    # ------------------------------------------------------------------ helpers
    def _autocast(self):
        return torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp)

    def _query(self, uv: np.ndarray, t_src: np.ndarray, t_tgt: np.ndarray) -> dict:
        d = self.device
        return {
            "u": torch.from_numpy(uv[:, 0].astype(np.float32)).to(d),
            "v": torch.from_numpy(uv[:, 1].astype(np.float32)).to(d),
            "t_src": torch.from_numpy(t_src.astype(np.int64)).to(d),
            "t_tgt": torch.from_numpy(t_tgt.astype(np.int64)).to(d),
            "t_cam": torch.from_numpy(t_tgt.astype(np.int64)).to(d),  # camera of the target frame
        }

    @torch.no_grad()
    def _decode_window(self, video_b, aspect, memory, uv: np.ndarray, t_src: np.ndarray, targets: np.ndarray):
        """uv [n,2] norm, t_src [n] local -> predictions for every local target: [n, len(targets), ...]."""
        n, m = uv.shape[0], len(targets)
        q = self._query(np.repeat(uv, m, 0), np.repeat(t_src, m), np.tile(targets, n))
        with self._autocast():
            out = self._decode(model=self.model, video_b=video_b, aspect_b=aspect, query=q,
                               chunk_size=self.query_chunk, memory_b=memory)
        return {k: v.numpy().reshape(n, m, *v.shape[1:]) for k, v in out.items()}

    def _windows(self, T: int) -> list[tuple[int, int]]:
        if T <= self.clip:
            return [(0, T)]
        starts, s = [], 0
        while True:
            starts.append(s)
            if s + self.clip >= T:
                break
            s += self.clip - 1
        starts[-1] = T - self.clip  # last window full length, may overlap more
        return [(s, s + self.clip) for s in starts]

    # --------------------------------------------------------------- prediction
    @torch.no_grad()
    def predict(self, video: np.ndarray, query_xy: np.ndarray, query_t: np.ndarray):
        """video uint8 [T,H,W,3]; query_xy [N,2] px of the video; query_t [N] int.

        Returns uv [N,T,2] (px), xyz [N,T,3] (camera frame of each frame), visible [N,T]."""
        T, H, W = video.shape[:3]
        N = query_xy.shape[0]
        query_t = np.asarray(query_t, dtype=np.int64)
        uv0 = np.stack([query_xy[:, 0] / max(W - 1, 1), query_xy[:, 1] / max(H - 1, 1)], -1)
        uv0 = np.clip(uv0, 0.0, 1.0).astype(np.float32)
        vid = self._resize_video(video, self.model_hw)  # [T,h,w,3] uint8
        aspect = torch.tensor([[W / max(H, 1)]], dtype=torch.float32, device=self.device)

        if self.mode == "anchor":
            with self._autocast():
                out = self._infer_tracks(model=self.model, video_model_rgb=vid, native_aspect_ratio=W / max(H, 1),
                                         query_uv_norm=uv0, query_chunk_size=self.query_chunk,
                                         query_src_indices_global=query_t)
            uvn, xyz = out["tracks_uv_norm"], out["tracks_xyz_local"]
            vis = 1 / (1 + np.exp(-out["tracks_visibility_logits"])) > self.vis_thresh
        else:
            uvn, xyz, vis = self._predict_chain(vid, aspect, uv0, query_t)

        uv = np.stack([uvn[..., 0] * (W - 1), uvn[..., 1] * (H - 1)], -1).astype(np.float32)
        return uv, xyz.astype(np.float32), vis

    def _predict_chain(self, vid, aspect, uv0, query_t):
        T, N = vid.shape[0], uv0.shape[0]
        wins = self._windows(T)
        uvn = np.full((N, T, 2), np.nan, np.float32)
        xyz = np.full((N, T, 3), np.nan, np.float32)
        logit = np.full((N, T), -np.inf, np.float32)
        # home window: the first window that contains the query frame
        home = np.array([next(k for k, (s, e) in enumerate(wins) if s <= t < e) for t in query_t])

        def clip_tensor(s, e):
            x = torch.from_numpy(vid[s:e]).to(self.device).float().div_(255.0)
            return x.permute(0, 3, 1, 2)[None]  # [1,S,3,h,w]

        g = (np.arange(self.grid) + 0.5) / self.grid
        grid_uv = np.stack(np.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2).astype(np.float32)

        def write(sel, s, e, pred, scale):
            frames = np.arange(s, e)
            uvn[sel[:, None], frames[None]] = pred["uv_2d"]
            xyz[sel[:, None], frames[None]] = pred["xyz_3d"] * scale
            logit[sel[:, None], frames[None]] = pred["visibility"]

        # ---- forward pass: encode each window once, cache its memory
        memories, scales, grid_depth_last = [], [], None
        for k, (s, e) in enumerate(wins):
            vb = clip_tensor(s, e)
            with self._autocast():
                mem = self._encode(model=self.model, video_b=vb, aspect_b=aspect)
            memories.append(mem)
            L = e - s
            # scale alignment on the frame shared with the previous window (local index 0)
            g0 = self._decode_window(vb, aspect, mem, grid_uv, np.zeros(len(grid_uv), np.int64), np.array([0]))
            z0 = g0["xyz_3d"][:, 0, 2]
            if k == 0:
                scale = 1.0
            else:
                prev_s, prev_e = wins[k - 1]
                shared = s - prev_s  # local index of frame s in the previous window
                gp = self._decode_window(clip_tensor(prev_s, prev_e), aspect, memories[k - 1], grid_uv,
                                         np.full(len(grid_uv), shared, np.int64), np.array([shared]))
                zp = gp["xyz_3d"][:, 0, 2] * scales[k - 1]
                ok = (z0 > 1e-6) & (zp > 1e-6)
                scale = float(np.median(zp[ok] / z0[ok])) if ok.any() else scales[k - 1]
            scales.append(scale)

            targets = np.arange(L)
            new = np.where(home == k)[0]
            if len(new):
                write(new, s, e, self._decode_window(vb, aspect, mem, uv0[new], query_t[new] - s, targets), scale)
            old = np.where(home < k)[0]
            if len(old):  # continue from the uv predicted on the shared first frame
                uv_start = np.clip(uvn[old, s], 0.0, 1.0)
                write(old, s, e, self._decode_window(vb, aspect, mem, uv_start, np.zeros(len(old), np.int64), targets), scale)

        # ---- backward pass: earlier windows, chained from the first frame of window k+1
        for k in range(len(wins) - 2, -1, -1):
            s, e = wins[k]
            sel = np.where(home > k)[0]
            if not len(sel):
                continue
            nxt = wins[k + 1][0]  # first frame of window k+1, inside window k
            uv_start = np.clip(uvn[sel, nxt], 0.0, 1.0)
            pred = self._decode_window(clip_tensor(s, e), aspect, memories[k], uv_start,
                                       np.full(len(sel), nxt - s, np.int64), np.arange(nxt - s + 1))
            frames = np.arange(s, nxt + 1)
            uvn[sel[:, None], frames[None]] = pred["uv_2d"]
            xyz[sel[:, None], frames[None]] = pred["xyz_3d"] * scales[k]
            logit[sel[:, None], frames[None]] = pred["visibility"]

        vis = 1 / (1 + np.exp(-logit)) > self.vis_thresh
        return uvn, xyz, vis

    # --------------------------------------------------------------- public API
    def track2d(self, video: np.ndarray, query_points: np.ndarray):
        """TAP-Vid convention: query_points [N,3] as [t,y,x] px.
        Returns tracks [N,T,2] ([x,y] px) and occluded [N,T]."""
        uv, _, vis = self.predict(video, query_points[:, [2, 1]], np.round(query_points[:, 0]).astype(int))
        for i, t in enumerate(np.round(query_points[:, 0]).astype(int)):
            vis[i, t] = True
        return uv, ~vis

    def track3d(self, video: np.ndarray, queries_xyt: np.ndarray):
        """TAPVid-3D convention: queries_xyt [N,3] as (x, y, t) px.
        Returns tracks_xyz [T,N,3], visibility [T,N], tracks_2d [T,N,2]."""
        q_t = np.round(queries_xyt[:, 2]).astype(int)
        uv, xyz, vis = self.predict(video, queries_xyt[:, :2], q_t)
        vis[np.arange(len(q_t)), q_t] = True
        return xyz.transpose(1, 0, 2), vis.T, uv.transpose(1, 0, 2)
