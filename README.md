# 2D and 3D Point Tracking using VGGT and D4RT

Project 3, Advanced Machine Learning 2026/27.

## Layout
| Path | Content |
|---|---|
| `dataset/tapvid.py` | TAP-Vid loader (DAVIS / RGB-Stacking pickle), `first` and `strided` query sampling |
| `dataset/tapvid3d.py` | TAPVid-3D loader (npz generated with the tapnet scripts) |
| `models/vggt_tracker.py` | VGGT: 2D tracking (track head) and 3D adaptation (track + VGGT depth + intrinsics) |
| `models/d4rt_tracker.py` | D4RT via OpenD4RT: 3D tracking (`t_cam = t_tgt`) and 2D tracking (uv head) |
| `models/baselines/` | mandatory baselines (to do) |
| `utils/metrics.py` | official TAP-Vid metrics (ported) and TAPVid-3D metrics |
| `utils/tapvid3d_metrics.py` | verbatim copy of tapnet's TAPVid-3D metrics |
| `utils/subset_stats.py` | per-video ground-truth statistics used to select the subsets |
| `utils/visualize.py` | qualitative plots, 2D and 3D |
| `eval.py` | runs one model on a (sub)set, writes one CSV row of metrics per video |
| `notebooks/01_vggt_subset_exploration.ipynb` | Colab notebook for step 3.2 with VGGT on TAP-Vid (2D) and TAPVid-3D (3D) |
| `documentation/` | notes on the four papers (English and Italian) |

## Workflow (Lab 3)
1. On your computer: edit the code, then `git add .`, `git commit -m "..."`, `git push`.
2. On Colab: open `notebooks/01_vggt_subset_exploration.ipynb` (File > Open notebook > GitHub), set `REPO_URL`
   and `DRIVE_DIR` in the first setup cell and run it. It clones the repo (or `git pull`s it),
   clones VGGT into `/content/third_party/` and downloads TAP-Vid-DAVIS and TAPVid-3D (PStudio, DriveTrack).
   VGGT is run on both benchmarks (2D: track head; 3D: track head + VGGT depth + intrinsics).
3. Results (CSV, predictions) and the generated TAPVid-3D clips are stored
   on Google Drive (`DRIVE_DIR`), so they survive the end of the Colab session.

Datasets, checkpoints and results are never committed (see `.gitignore`).

## Command line
```bash
python -m utils.subset_stats --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl --out results/stats_davis.csv
python eval.py --benchmark tapvid --data data/tapvid_davis/tapvid_davis.pkl --model vggt \
    --videos breakdance blackswan --out results/vggt_davis.csv
python -m utils.subset_stats --benchmark tapvid3d --data data/tapvid3d --sources pstudio drivetrack --out results/stats_3d.csv
python eval.py --benchmark tapvid3d --data data/tapvid3d --sources pstudio drivetrack --model d4rt \
    --d4rt-repo third_party/Open-d4rt --d4rt-ckpt checkpoints/OpenD4RT_48CLIP_slim --out results/d4rt_3d.csv
```
