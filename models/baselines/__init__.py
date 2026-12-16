"""Mandatory 2D baselines (project step 3.3), same interface as models/vggt_tracker.py:

    tracker.track2d(video uint8 [T,H,W,3], query_points [N,3] as [t,y,x] px of `video`)
        -> tracks [N,T,2] ([x,y] px of `video`), occluded [N,T]

  lk.LKTracker            pyramidal Lucas-Kanade (OpenCV)
  dinov3.DINOv3Tracker    4 DINOv3 feature-matching variants (Sim, Proto, LK+DINOv3, ConstVel)
  cotracker.CoTracker3    CoTracker3 offline (torch.hub)
"""
