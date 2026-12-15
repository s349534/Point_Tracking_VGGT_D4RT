# TAPVid-3D: A Benchmark for Tracking Any Point in 3D

> **Paper:** S. Koppula\*, I. Rocco\*, Y. Yang, J. Heyward, J. Carreira, A. Zisserman, G. Brostow, C. Doersch (Google DeepMind, UCL, Oxford). *NeurIPS 2024, Datasets & Benchmarks track* (per the repo's BibTeX). arXiv: [2407.05921](https://arxiv.org/abs/2407.05921). Version read: HTML v2, 27 August 2024.
> **Project page:** [tapvid3d.github.io](https://tapvid3d.github.io/). This is the link given in the project brief.
> **Code and data:** [google-deepmind/tapnet/tapvid3d](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d).
> **Sources for these notes:** the project page, the paper text (arXiv HTML v2), the `tapnet/tapvid3d` README, and the official code `evaluation/metrics.py` and `evaluation/evaluate_model.py`. Anything inferred rather than stated explicitly is marked *(inference)*. For the 2D benchmark see [TAP-Vid.md](TAP-Vid.md).

---

## 1. The problem: Tracking Any Point in 3D (TAP-3D)

### Formal definition
- **Input**: a video and a set of **query points** `q = (x_q, y_q, t_q)`. Each query is a 2D pixel position in a query frame `t_q`, and the point is assumed to be visible at that frame. Each clip also comes with the camera **intrinsics** `(fx, fy, cx, cy)`. Baselines use them to unproject 2D tracks into 3D, although the paper does not formally list them as a task input.
- **Output**, for each query and each frame `t`:
  1. a **3D position** `(X, Y, Z)` **in metres, in the camera coordinate frame of frame `t`**;
  2. a binary **visibility** flag.
- Because coordinates are in the camera frame of each frame, **camera motion is part of the ground-truth trajectory**. A point that is static in the world still moves if the camera moves.

### Differences from related tasks
| Task | Difference from TAP-3D |
|---|---|
| 2D TAP (TAP-Vid) | TAP-3D adds **metric depth**. If the predicted depths are correct, the 3D metrics reduce to the 2D ones |
| Scene flow | Scene flow is **instantaneous and dense** (between two frames). TAP-3D is **long-range** (tens to hundreds of frames), **sparse** (query points only) and **occlusion-aware** |
| 3D reconstruction / monocular depth | TAP-3D is a per-point tracking task that needs no dense per-video reconstruction and no 3D shape prior |
| 3D pose / object tracking | No known 3D model or articulation is required |

In the paper's Table 1, TAP-3D is the only task with all six properties: long-term continuity, 3D, pixel-level occlusion, pixel-level motion, non-rigid surfaces, and no prior 3D model.

---

## 2. The three data sources

| Source | #Clips (minival) | Trajectories/clip | Frames/clip | #Videos | #Scenes | Resolution | fps |
|---|---|---|---|---|---|---|---|
| **Aria Digital Twin (ADT)** | 1,956 (50) | 1,024 | 300 | 215 | 22 | 512×512 | 30 |
| **DriveTrack (Waymo Open)** | 2,457 (50) | 256 | 25–300 | 2,457 | 252 | 1920×1280 | 10 |
| **Panoptic Studio (PStudio)** | 156 (50) | 50 | 150 | 156 | 1 | 640×360 | 30 |
| **Total TAPVid-3D** | **4,569 (150)** | 50–1,024 | 25–300 | 2,828 | 255 | Multiple | 10/30 |

- The abstract and the website talk about "4,000+ real-world videos". In fact these are **4,569 clips** drawn from 2,828 source videos.
- The "**2.1 million** metric 3D trajectories" figure appears only on the website, not in the paper text.
- **Splits**:
  - **minival**: 50 clips per source, 150 in total. It is lightweight and intended for quick evaluation.
  - **full_eval**: all the remaining clips. The paper sometimes calls it "full_test".
- The benchmark is **for evaluation only, not for training**.

### 2.1 Aria Digital Twin (ADT): indoor, egocentric
- **Source**: real footage from Aria glasses, recorded in studios that mimic households. A **digital replica** (3D models) of each studio provides pseudo-ground truth: segmentation masks, 3D object poses, depth maps and camera poses (extrinsics).
- **Trajectory generation**:
  1. The query pixel is unprojected using its depth: `Q_cam = K⁻¹ (x_q, y_q, 1)ᵀ · D_tq(x_q, y_q)`.
  2. The segmentation mask gives the ID of the object the point belongs to.
  3. The point is moved into the object's local frame, then propagated to every frame with the object pose and the camera pose:

     $$(Q_{cam})_t = (P^{w}_{cam})_t \, (P^{obj}_{w})_t \, Q_{obj}$$

     The point therefore stays rigidly attached to its object.
- **Visibility**: the depth of the projected point is compared with the depth map, and the hands are excluded:

  $$v_t = \mathbb{1}\big[\, |Z((Q_{cam})_t) - D_t(u,v)| < \delta \,\big] \cdot (1 - H_t(u,v))$$

  Here `H_t` is a hand mask from a pretrained segmentation model, because hands are not in the digital replica. The paper does not give the value of `δ`.

### 2.2 DriveTrack (Waymo Open): driving
- **Source**: Waymo Open videos, with the DriveTrack pipeline. Every frame has a time-synchronised **LiDAR** point cloud.
- **Trajectory generation**:
  - At a sampling time, the LiDAR points inside the **manually annotated 3D bounding box** of a randomly chosen vehicle are selected.
  - They are propagated over the whole video assuming the vehicle is **rigid** and following the box pose, then transformed into the camera frame.
- **Visibility**: a dense depth map is obtained by interpolating the sparse LiDAR. A point is marked **not visible** if its depth exceeds the map by more than **5% (relative)**.
- **Queries**: `t_q` is sampled uniformly among the frames where the point is visible, and `(x_q, y_q)` is the projection of the 3D point.
- Recorded on public roads in 6 US cities.

### 2.3 Panoptic Studio (PStudio): people in a multi-camera dome
- **Source**: a dome of **static cameras** with actors performing actions.
- **Trajectory generation**: from the pretrained **Dynamic 3D Gaussians** reconstructions (Luiten et al.). A rigid 3D Gaussian Splatting is fitted on the first frame using several views, and later frames are modelled with an as-rigid-as-possible motion.
  - A pseudo-GT depth map is rendered from the Gaussians and the query is unprojected.
  - The **nearest Gaussian** at time `t_q` is found:

    $$i^* = \arg\min_i \big\| (Q_{cam})_{t_q} - (P^{w}_{cam})_{t_q} (\mu_i)_{t_q} \big\|$$

  - The 3D track is the trajectory of that Gaussian's centre, and the 2D query is re-projected from it.
- **Visibility**: the same depth comparison as ADT, without the hand term.
- Only the **deforming foreground characters** are tracked. The background is trivial because the cameras are static.
- The npz files have **no extrinsics** (static camera).

### 2.4 Cleaning and validation
- **Visibility flicker**: queries are oversampled, and tracks whose visibility flips more than 10% of the number of frames are discarded.
- **Off-object tracks**: tracks that leave the object while visible are removed using instance segmentation masks. For DriveTrack, SAM is prompted with the geometric median of the trajectories, which removes about 2–3% of the initial tracks.
- **PStudio**: tracks are kept only if they lie on the foreground masks at least 75% of the time across viewpoints.
- **Static tracks**: a track is static if all its positions are within 1 cm of each other. About 10 DriveTrack videos have them, usually stopped cars.
- A sample of the videos was also checked by hand.

---

## 3. Evaluation protocol

### Coordinates and resolution
- Metrics are computed **in metres, in the GT camera coordinate frame**, frame by frame.
- The pixel thresholds are converted to metres using intrinsics rescaled to the evaluation resolution:
  - the **paper** says "fixed 256×256, as in TAP-Vid";
  - the **code** (`evaluate_model.py`) instead multiplies all intrinsics by `s = 256 / min(H, W)`, so the **short side becomes 256 and the aspect ratio is preserved**.

### Frames evaluated
In the official code **all frames** of each track are evaluated, including the frames **before** the query and the **query frame itself**. This differs from TAP-Vid, where the query frame is always excluded. The query is only used to choose the frame on which the scale factor is computed (sections 3.1 and 4).

### 3.1 Scale ambiguity: the three scaling modes
A monocular method can only estimate 3D **up to a scale factor**. Before computing the metrics, the predictions are therefore rescaled:

| Mode | Paper definition | Official code | What the method must get right |
|---|---|---|---|
| **Global median** (**main metric**, Table 3) | A single factor for the whole video: median of the ratios `‖P‖ / ‖P̂‖` | `nanmedian(‖P_gt‖) / nanmedian(‖P̂‖)`, a **ratio of medians** of the 3D norms, over points visible in both GT and prediction | The **whole scene** up to a single scale, consistent across space and time |
| **Per-trajectory** | One factor per track: `‖P_tq‖ / ‖P̂_tq‖` at the query frame | `Z_gt(t_q) / Ẑ(t_q)`, using the **z component**, not the norm | Only the **relative depth** of each point with respect to its query frame |
| **Local neighbourhood** | For each track `i`, a "tubelet" of all GT tracks `j` with `‖P^j_t − P^i_t‖ < τ` in the same frame, rescaled with track `i`'s factor and evaluated as one block. `τ` = 3 cm (ADT, PStudio), 10 cm (DriveTrack) | Default `local_neighborhood_thresh = 0.05` (**5 cm for all sources**). `evaluate_model.py` does not change it | **Local** geometric consistency between nearby points |

The looser the scaling, the higher the AJ: **per-trajectory ≥ local neighbourhood ≥ global median**.

The code also has modes the paper does not describe: `mean`, `none`, `reproduce_2d` and `median_on_queries`.

### Aggregation
1. The metrics are computed **per video**, summing over all tracks and frames.
2. They are averaged over the videos of each source.
3. The "Average" column is the **mean of the three sources with equal weight**, not the mean over all videos.

**Warning:** in `evaluate_model.py`, if a prediction file is missing or the metric computation fails, the video gets **0 on every metric** and is still counted in the mean. Errors therefore lower the averages silently.

---

## 4. Metrics

**Notation**, for track `i` and frame `t`:
- `P` = GT 3D position, `P̂` = predicted (and rescaled) 3D position;
- `v` = visible in the GT, `v̂` = predicted visible.

### 4.1 Depth-adaptive threshold
The 2D pixel thresholds are "unprojected" into metres using the GT depth of the point:

$$\delta_{3D}(P) = Z(P) \cdot \frac{\delta_{2D}}{f}, \qquad \delta_{2D} \in \{1, 2, 4, 8, 16\}\ \text{px}, \qquad f = \sqrt{f_x f_y}$$

- `Z` is the **GT** depth (z coordinate in the camera frame), not the predicted one.
- `f` is the mean focal length, computed from the intrinsics rescaled to the evaluation resolution.
- **Consequence:** the tolerance **grows linearly with depth**. A 10 cm error is serious on a nearby point and acceptable on a distant one. This is consistent with the uncertainty of monocular depth.

The comparison is strict (`<`). An alternative version uses **fixed metric thresholds**: 1 cm, 4 cm, 16 cm, 64 cm and 2.56 m (code map `{1: 0.01, 2: 0.04, 4: 0.16, 8: 0.64, 16: 2.56}`).

### 4.2 APD: Average Percent of points within δ (3D)
The 3D version of TAP-Vid's `<δ_avg`. It is computed **only on GT-visible points** and **ignores** the predicted visibility:

$$\text{APD}_{\delta} = \frac{1}{V}\sum_{i,t} v^i_t \cdot \mathbb{1}\big[\, \|\hat P^i_t - P^i_t\| < \delta_{3D}(P^i_t) \,\big], \qquad V = \sum_{i,t} v^i_t$$

The reported APD is the **mean over the 5 thresholds** (`average_pts_within_thresh`). With perfect depth, APD_3D equals APD_2D.

### 4.3 OA: Occlusion Accuracy
Fraction of (track, frame) pairs where the predicted visibility matches the GT: the mean of `1[v̂ = v]`. It is identical to TAP-Vid's OA.

### 4.4 3D-AJ: 3D Average Jaccard (main metric)
With `α = 1[ ‖P̂ − P‖ < δ_3D(P) ]`:

$$\text{AJ}_\delta = \frac{\sum_{i,t} v\,\hat v\,\alpha}{\sum_{i,t} v \;+\; \sum_{i,t} (1-v)\,\hat v \;+\; \sum_{i,t} v\,\hat v\,(1-\alpha)}
\qquad
\text{3D-AJ} = \frac{1}{5}\sum_{\delta} \text{AJ}_\delta$$

- **TP** (numerator): visible in the GT, predicted visible and within the threshold.
- **Denominator**: GT positives (= TP + FN), plus predicted-visible points that are occluded in the GT, plus predicted-visible points beyond the threshold.

The structure is the same as 2D AJ. A visible point that is predicted visible but too far away counts both as FN and as FP. With perfect depth, 3D-AJ reduces to 2D-AJ.

Official function:
```
compute_tapvid3d_metrics(gt_occluded, gt_tracks, pred_occluded, pred_tracks,
                         intrinsics_params, get_trackwise_metrics=False,
                         scaling='median', query_points=None,
                         use_fixed_metric_threshold=False,
                         local_neighborhood_thresh=0.05, order='n t')
```
Returned keys: `occlusion_accuracy`, `pts_within_{1,2,4,8,16}`, `jaccard_{1,2,4,8,16}`, `average_pts_within_thresh` (= **APD**) and `average_jaccard` (= **3D-AJ**).

---

## 5. Baselines

The baselines fall into three families:

1. **2D tracker + monocular depth**: TAPIR, BootsTAPIR and CoTracker, lifted into 3D with **ZoeDepth**. The 2D point is unprojected with the intrinsics and the depth predicted by ZoeDepth.
2. **2D tracker + SfM**: the same trackers, with the 2D tracks imported into **COLMAP**. COLMAP runs incremental mapping and the points are converted to camera coordinates using the predicted extrinsics.
3. **Native 3D methods**:
   - **SpatialTracker**, which uses ZoeDepth internally.
   - **TAPIR-3D**, the authors' variant trained only on Kubric with 3D GT. It predicts the log-depth of each point relative to the query point, with an L1 loss.
   - **Static**: unprojects the query with the GT depth and keeps the point fixed in the camera frame. It is a lower bound, and it still uses the GT depth at the query.

---

## 6. Results

### Table 3: global median scaling (main metric)
3D-AJ per source, plus the average APD and OA. Rows marked \* are minival; all others are full_eval.

| Method | 3D-AJ ADT | 3D-AJ DriveTrack | 3D-AJ PStudio | **3D-AJ Avg** | APD Avg | OA Avg |
|---|---|---|---|---|---|---|
| Static | 4.9 | 3.9 | 5.9 | 4.9 | 9.4 | 70.7 |
| TAPIR + COLMAP | 7.1 | 8.9 | 6.1 | 7.4 | 12.4 | 76.1 |
| CoTracker + COLMAP | 8.0 | 11.7 | 8.1 | **9.3** | 15.0 | 79.1 |
| BootsTAPIR + COLMAP | 9.1 | **11.8** | 6.9 | **9.3** | 14.9 | 81.4 |
| TAPIR + ZoeDepth | 9.0 | 5.2 | 10.7 | 8.3 | 13.8 | 80.0 |
| CoTracker + ZoeDepth | **10.0** | 5.0 | 11.2 | 8.7 | 14.8 | 83.4 |
| BootsTAPIR + ZoeDepth | 9.9 | 5.4 | **11.3** | 8.8 | 14.8 | **84.8** |
| TAPIR-3D | 2.5 | 3.2 | 3.6 | 3.1 | 5.9 | 82.8 |
| SpatialTracker | 9.9 | 6.2 | 10.9 | 9.0 | **15.5** | 83.7 |
| BootsTAPIR + COLMAP\* | 7.3 | 9.3 | 6.2 | 7.6 | 12.4 | 79.5 |
| BootsTAPIR + ZoeDepth\* | 8.6 | 5.1 | 10.2 | 8.0 | 13.6 | 84.1 |
| SpatialTracker\* | 9.2 | 5.8 | 9.8 | 8.3 | 14.3 | 83.4 |

### Comparison with 2D (Table 4: the same trackers on the GT projected into 2D)
| Tracker | 2D-AJ ADT | 2D-AJ DriveTrack | 2D-AJ PStudio | 2D-AJ Total | APD | OA |
|---|---|---|---|---|---|---|
| TAPIR | 48.6 | 57.2 | 48.7 | 53.2 | 67.4 | 80.5 |
| CoTracker | 54.2 | 59.8 | 51.0 | 57.2 | 74.2 | 84.5 |
| BootsTAPIR | 54.7 | 62.9 | 52.4 | 59.1 | 74.7 | 85.6 |

### Other scalings (3D-AJ Avg / APD Avg / OA Avg)
| Method | Per-trajectory (Tab. 5) | Local neighbourhood (Tab. 6) | Fixed metric thresholds, median (Tab. 7) |
|---|---|---|---|
| Static | 5.5 / 11.0 / 70.7 | 5.5 / 10.9 / 70.8 | 19.6 / 32.1 / 70.7 |
| TAPIR + COLMAP | 18.4 / 27.3 / 76.1 | 15.5 / 23.7 / 76.1 | 21.6 / 31.9 / 76.1 |
| CoTracker + COLMAP | 19.1 / 28.9 / 79.1 | 17.0 / 26.1 / 79.2 | 24.4 / 34.4 / 79.1 |
| BootsTAPIR + COLMAP | **20.6** / 30.4 / 81.4 | **17.8** / 27.0 / 81.5 | 24.7 / 34.7 / 81.4 |
| TAPIR + ZoeDepth | 11.9 / 18.8 / 80.0 | 11.0 / 17.6 / 80.1 | 26.1 / 37.6 / 80.0 |
| CoTracker + ZoeDepth | 12.0 / 19.8 / 83.4 | 11.4 / 18.8 / 83.5 | 27.8 / 38.8 / 83.4 |
| BootsTAPIR + ZoeDepth | 12.3 / 20.0 / 84.8 | 11.6 / 18.9 / 84.9 | 28.3 / 39.2 / 84.8 |
| TAPIR-3D | 8.6 / 15.0 / 82.8 | 6.1 / 11.0 / 82.8 | 17.0 / 25.6 / 82.8 |
| SpatialTracker | 13.6 / 22.5 / 83.7 | 12.0 / 19.9 / 83.8 | **28.5** / 40.2 / 83.7 |

### Authors' conclusions
- **3D tracking is far harder than 2D**: 2D-AJ is 53–59, while the best 3D-AJ is about 9 under median scaling. The main failure modes are noisy depth, **scale drift over time** and **inconsistent scale across space**.
- **It depends on the source**:
  - ZoeDepth does better on PStudio, where almost everything moves.
  - COLMAP does better on DriveTrack, where the camera moves a lot. However, COLMAP "completely fails" to reconstruct moving content.
- **The scaling mode changes the ranking**: BootsTAPIR + COLMAP is first under per-trajectory and local scaling, but ties under median scaling.
- **TAPIR-3D** is poor under global and local scaling, but competitive on DriveTrack under per-trajectory scaling.
- The **Static** baseline (4.9) is far below the others, which shows that tracking motion really matters.
- The authors suggest **combining** the strengths of the three families: 2D tracking, monocular depth and SfM geometry.

---

## 7. Stated limitations

- The three sources do not cover every domain: indoor lab scenes, US roads and one studio.
- The annotations are automatic and can contain sensor noise, despite the filtering.
- Only **solid, opaque** objects are evaluated.
- ADT and PStudio are lab settings with consenting participants, and DriveTrack covers 6 US cities, so there may be biases.
- The dataset is **not intended for training**.

---

## 8. Practical notes for the project (from the README and the official code)

- **Installation**:
  - metrics only: `pip install "git+https://github.com/google-deepmind/tapnet.git"[tapvid3d_eval]`;
  - data generation as well: add `tapvid3d_generation`.
- **Data generation**: there is no direct download. The npz files are **generated** locally with `generate_adt`, `generate_pstudio` and `generate_drivetrack` (see `generate_all.sh`). Use `--split=minival` for minival only.
  - ADT requires accepting the Aria terms and using `aria_dataset_downloader`.
  - Every source has its own licence (Waymo Open, Aria, Panoptic).
  - The output is about 4,500 npz files in `tapvid3d_dataset/{adt,pstudio,drivetrack}`.
- **npz format**. The code reads these keys; the README writes some of them differently, so trust the code:

  | Key | Shape | Content |
  |---|---|---|
  | `images_jpeg_bytes` | `[T]` JPEG bytes | Frames to decode |
  | `tracks_XYZ` | `[T, N, 3]` | 3D positions in **metres**, camera frame (the README writes `tracks_xyz`) |
  | `visibility` | `[T, N]` | Visibility flag |
  | `queries_xyt` | `[N, 3]` | Query as **`(x, y, t)`** (careful: TAP-Vid uses `[t, y, x]`) |
  | `fx_fy_cx_cy` | `[4]` | Intrinsics (the README calls them `intrinsics`) |
  | `extrinsics_w2c` | `[T, 4, 4]` | World→camera; only ADT and DriveTrack |

  Note that the order here is `[T, N, ...]` (time first), while TAP-Vid uses `[N, T, ...]`.
- **Predictions** for `evaluate_model.py` go in one npz per video, with the same name as the GT file, containing `tracks_XYZ` and `visibility`. The flags are:
  - `--tapvid3d_dir` and `--tapvid3d_predictions`: GT and prediction folders;
  - `--use_minival` (default True);
  - `--depth_scalings` (default `median`);
  - `--data_sources_to_evaluate`.
- **For project Q10**: report 3D-AJ, APD and OA with **median** scaling, which is the paper's main metric, and state the scaling you used.
- **Camera poses**: the brief warns that baselines built from 2D tracking + depth need a coherent reference frame. The benchmark GT is in the **camera frame of each frame**. A tracker + depth unprojected frame by frame is already in that frame. But any method that reasons in world coordinates must be converted back to the camera frame with the poses: VGGT's poses, or the GT `extrinsics_w2c` if their use is declared. One example is a constant-velocity model in 3D, where camera motion should be removed first *(inference)*.
- **Scale**: VGGT and Depth Anything 3 produce geometry up to scale (or with an estimated metric scale). Median scaling compensates for one global factor, but not for scale drift across frames. This is one of the failure modes the authors highlight.

---

## 9. Unclear or inconsistent points in the sources

1. **Counts**: "4,000+ videos" in the abstract, but Table 2 lists 4,569 clips from 2,828 videos. The per-source scenes (22 + 252 + 1 = 275) do not add up to the total of 255.
2. The "**2.1M** trajectories" figure is only on the website.
3. **Split name**: "full_test" in one section of the paper, "full_eval" in the tables and the code.
4. **File format**: the paper appendix mentions `.npy` with `tracks_xyz` / `query_xyt` / `camera_intrinsics`. The README says `.npz` with `tracks_xyz` / `queries_xyt` / `intrinsics`. The code reads `tracks_XYZ`, `queries_xyt`, `fx_fy_cx_cy`.
5. **Median scaling**: the paper says "median of the ratios", the code computes a "ratio of the medians" of the norms.
6. **Per-trajectory and local scaling**: the paper uses the norm `‖P‖`, the code uses the `z` component.
7. **Local τ**: 3 / 10 cm in the paper, a fixed 5 cm default in the code.
8. **Resolution**: "fixed 256×256" in the paper; the code scales the short side to 256 and preserves the aspect ratio.
9. **Frames evaluated**: the code evaluates all frames, including those before the query and the query frame itself; the paper does not discuss this.
10. Videos with missing predictions count as 0 in the mean.
11. The paper's APD formula is for a single threshold. The reported value is the mean over the 5 thresholds.
12. The README mentions `./run_all.sh`, but the repo contains `generate_all.sh`.
13. The value of `δ` in the ADT visibility test and the query-sampling procedure for ADT and PStudio are not stated in the text.
14. Dataset size in GB is not stated.
