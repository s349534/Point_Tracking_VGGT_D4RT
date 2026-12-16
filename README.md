# 2D and 3D Point Tracking using VGGT and D4RT

Project 3, Advanced Machine Learning 2026/27.

## Layout
| Path | Content |
|---|---|
| `dataset/tapvid.py` | TAP-Vid loader (DAVIS + RGB-Stacking pickles, ids `DAVIS/...`, `RGB/seq_XX`), query modes `first` / `strided` / `frame0`, uniform temporal sampling |
| `dataset/tapvid3d.py` | TAPVid-3D loader (npz generated with the tapnet scripts) |
| `models/vggt_tracker.py` | VGGT: 2D tracking (track head) and 3D adaptation (track + VGGT depth + intrinsics) |
| `models/d4rt_tracker.py` | D4RT via OpenD4RT: 3D tracking (`t_cam = t_tgt`) and 2D tracking (uv head) |
| `models/baselines/` | 2D baselines: Lucas-Kanade, 4 DINOv3 feature-matching variants, CoTracker3 |
| `utils/metrics.py` | official TAP-Vid metrics (ported) and TAPVid-3D metrics |
| `utils/tapvid3d_metrics.py` | verbatim copy of tapnet's TAPVid-3D metrics |
| `utils/subset_stats.py` | per-video ground-truth statistics (speed, acceleration, occlusion) and error diagnostics |
| `utils/visualize.py` | qualitative plots, 2D and 3D |
| `eval.py` | runs one model on a (sub)set, writes one CSV row of metrics per video |
| `notebooks/01_vggt_2d.ipynb` | Colab notebook, 2D: VGGT on 80 TAP-Vid videos, subset, baselines (LK, DINOv3, CoTracker3), Q6 table, qualitatives |
| `notebooks/02_d4rt_2d.ipynb` | Colab notebook, 2D: D4RT (OpenD4RT, 32-frame checkpoint) on the same subset and protocol, full Q6 table |
| `subsets/` | video lists of the selected subsets |
| `reference/collega/` | scripts, results (JSON) and notes of the group's first 2D analysis, used by the notebooks for comparison |
| `documentation/` | notes on the four papers (English and Italian) |

## Workflow (Lab 3)
1. On your computer: edit the code, then `git add .`, `git commit -m "..."`, `git push`.
2. On Colab: open `notebooks/01_vggt_2d.ipynb`, then `notebooks/02_d4rt_2d.ipynb` (File > Open notebook > GitHub).
   The first setup cell clones the repo (or `git pull`s it); the next ones clone VGGT / OpenD4RT into
   `/content/third_party/` and download the datasets and the OpenD4RT checkpoint.
3. Results (CSV, predictions, subset, tables, figures) and the slim D4RT checkpoint are stored on Google Drive
   (`DRIVE_DIR`), so they survive the end of the Colab session. Notebook 02 reads the subset and the CSVs of notebook 01.

The 3D part (TAPVid-3D) is still available from the command line (`--benchmark tapvid3d`, see below).

Datasets, checkpoints and results are never committed (see `.gitignore`).

## Command line
```bash
# 2D, protocol of the first analysis (25 frames, queries on frame 0), DAVIS + RGB-Stacking
python eval.py --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl data/tapvid_rgb_stacking/tapvid_rgb_stacking.pkl \
    --num-frames 25 --query-mode frame0 --model vggt --out results/vggt_80.csv
python eval.py --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl data/tapvid_rgb_stacking/tapvid_rgb_stacking.pkl \
    --num-frames 25 --query-mode frame0 --subset-file subsets/subset_2d_colleague.txt --model baselines --out results/baselines.csv
python eval.py --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl data/tapvid_rgb_stacking/tapvid_rgb_stacking.pkl \
    --num-frames 25 --query-mode frame0 --subset-file subsets/subset_2d_colleague.txt --model d4rt --d4rt-no-amp \
    --d4rt-repo third_party/Open-d4rt --d4rt-ckpt checkpoints/OpenD4RT_32CLIP_slim --out results/d4rt_subset.csv
python -m utils.subset_stats --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl --out results/stats_davis.csv
python eval.py --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl --model vggt \
    --videos DAVIS/breakdance DAVIS/blackswan --out results/vggt_davis.csv
python -m utils.subset_stats --benchmark tapvid3d --data data/tapvid3d --sources pstudio drivetrack --out results/stats_3d.csv
python eval.py --benchmark tapvid3d --data data/tapvid3d --sources pstudio drivetrack --model d4rt \
    --d4rt-repo third_party/Open-d4rt --d4rt-ckpt checkpoints/OpenD4RT_48CLIP_slim --out results/d4rt_3d.csv
```
