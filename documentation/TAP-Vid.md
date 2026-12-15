# TAP-Vid: A Benchmark for Tracking Any Point in a Video

> **Paper:** C. Doersch, A. Gupta, L. Markeeva, A. Recasens, L. Smaira, Y. Aytar, J. Carreira, A. Zisserman, Y. Yang (DeepMind, VGG Oxford). *NeurIPS 2022, Datasets & Benchmarks track.* arXiv: [2211.03726](https://arxiv.org/abs/2211.03726). Version read: v2, 31 March 2023.
> **Code and data:** [google-deepmind/tapnet](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md). This is the link given in the project brief.
> **Sources for these notes:** the paper text (arXiv HTML v2), the `tapnet/tapvid` README, and the official evaluation code `tapnet/tapvid/evaluation_datasets.py`. Anything inferred rather than stated explicitly is marked *(inference)*.

---

## 1. The problem: Tracking Any Point (TAP)

### Formal definition
- **Input**: a video and a set of **query points** `(x, y, t)`. Each query is a 2D position in a reference frame `t`.
- **Output**, for each query and each frame `t'` of the video:
  1. a position `(x_t', y_t')`, i.e. where that physical point is now;
  2. a binary **occlusion** flag `o_t'`, i.e. whether the point is visible or not.
- When the point is occluded, the predicted position is considered *meaningless* and is not evaluated.
- The point must be followed **on the same physical surface** for the whole video (clips of about 10 s). The method is **class-agnostic** and must also work on deformable and weakly textured objects.

### Scope restriction
The point and its surface must be identifiable **unambiguously from a single pixel**. For this reason **liquids, gases and transparent objects are excluded**.
Not every point needs to be annotated: evaluation only requires a **sufficiently random sample** of the trackable points.

### Differences from related tasks

| Task | Limitation compared to TAP |
|---|---|
| Box / segment tracking | Limited information about deformation and rotation |
| Optical flow | Works only on **pairs of frames** and does little occlusion estimation. TAP is "optical flow over long time horizons, with occlusion estimation" |
| Keypoint matching (SfM) | Sparse matching, struggles with deformable or weakly textured objects, mostly on static scenes |
| Semantic keypoint tracking (faces, hands, poses) | Keypoints hand-picked per category, so not class-agnostic |
| PIPs (concurrent work) | Evaluated mainly on BADJA, which has only 9 videos |

---

## 2. The four datasets

| Dataset | #Videos | Avg. points/video | #Frames | Original resolution | Type | Evaluation resolution |
|---|---|---|---|---|---|---|
| **TAP-Vid-Kinetics** | 1,189 | 26.3 | 250 | ≥ 720p | Real | 256×256 |
| **TAP-Vid-DAVIS** | 30 | 21.7 | 34–104 | 1080p | Real | 256×256 |
| **TAP-Vid-Kubric** | 38,325 train / 799 val | flexible | 24 | 256×256 | Synthetic | 256×256 |
| **TAP-Vid-RGB-Stacking** | 50 | 30 | 250 | 256×256 | Synthetic | 256×256 |

In total, **31,951 points** (31,301 + 650) were annotated by hand on **1,219 real videos** (1,189 + 30).

### TAP-Vid-Kinetics (real)
- Videos taken from the **Kinetics-700 validation set**, sampled at random among those available at 720p or higher, because higher resolution helps annotation.
- "In the wild" YouTube clips: several moving objects, moving camera, non-ideal lighting.
- 10 s long, resampled to **25 fps**, so **250 frames**.
- Annotation: up to **K = 10 objects** per video and **M = 3 points** per object.
- Point composition: 26.1% on people, 23.4% on clothing and 50.4% on other objects. The clips cover 532 Kinetics action categories.
- The number of videos can shrink over time, because videos removed from YouTube are also removed from the dataset. The README says "1000 videos", the paper says 1,189.

### TAP-Vid-DAVIS (real)
- **30 videos** from the **DAVIS 2017** validation set, chosen because they are hard for segment tracking.
- There is often a single salient object, so annotation uses **K = 5 objects** and **M = 5 points** per object.
- Annotated at **1080p** for extra precision, then evaluated at 256×256.
- The paper recommends it as the **validation set**.

### TAP-Vid-Kubric (synthetic)
- Based on Kubric's **MOVi-E**: physics simulated with Bullet, rendering with Blender, about 20 objects per scene.
- It is the benchmark's **training set**. The authors recommend training *only* on Kubric.
- The ground truth is exact and points can be sampled at will: 256 queries per video, balanced across objects.
- Training augmentation: crops with aspect ratio up to 2:1, keeping as little as 30% of the pixels.

### TAP-Vid-RGB-Stacking (synthetic)
- Simulated robotic stacking environment: 50 episodes in which a teleoperator manipulates geometric shapes ("triplet-4" set, front-left camera).
- 30 points per video: 20 on moving objects and 10 on static objects or the background. They are selected from 600 points sampled uniformly in the first frame.
- It is **very hard** because the objects are **textureless and rotationally symmetric**, and the gripper often occludes them.

### Synthetic ground truth (Kubric, RGB-Stacking)
1. The query is chosen in pixel space on a visible point.
2. The point is mapped into the object's local reference frame (using the depth map and the inverse object transform).
3. For each frame it is transformed to world coordinates with the known object pose, then projected into the image.
4. **Occlusion**: the depth of the projected point is compared with the rendered depth map, using the maximum over the 4 neighbouring pixels. If the point lies behind by **more than 1%**, it is marked occluded.

---

## 3. Semi-automatic annotation pipeline (real datasets)

The work was done by **15 hourly-paid annotators** (Google's crowdsourcing pool), with internal ethics review at DeepMind. On average it takes **about 3.3 hours of work** to annotate 30 points on a 10 s clip.

### The three stages
1. **Object selection.** The annotator picks up to K objects, favouring ones that are salient, present for a long time, moving, and sound-producing. Liquids, gases and transparent objects are excluded. A bounding box is drawn every 30 frames, plus a text label.
2. **Point annotation.** For each object the annotator picks M points and follows them frame by frame, marking the frames where the point is not visible. A track consists of an ENTER point, then MOVE points, then an EXIT point. If the point reappears after an occlusion, a new segment is opened with the same tag.
3. **Iterative refinement.** A second annotator checks and corrects. This repeats until the last annotator agrees with all labels; usually 4–5 annotators are needed.

### Optical-flow track assist
The core of the semi-automatic method:
- **RAFT** optical flow is computed over the whole video.
- When the annotator clicks a point `p_s` at frame `s`, the point is propagated with the flow (using bilinear interpolation) up to the last frame.
- When they click a second point `p_t` at frame `t`, the algorithm looks for the path `ρ` that **minimises the discrepancy with the flow**, with endpoint constraints `ρ_s = p_s` and `ρ_t = p_t`:

  $$\min_{\rho} \sum_{i=s}^{t-1} \big\| (\rho_{i+1} - \rho_i) - F(\rho_i) \big\|^2$$

  The problem is non-convex and is solved as a **shortest path on a graph** (Dijkstra-style search).
- If the two clicks are **fewer than 5 frames** apart, plain linear interpolation is used, because the flow does not help over such short intervals.
- On average the annotator clicks about 10.2 points per visible track segment, with a minimum of 2.

### Annotation quality
**Test on Kubric videos**, where the ground truth is known:
- With the flow assist, over 99% of annotated points are within 8 px of the truth, 96% within 4 px and 87% within 2 px.
- Annotation time drops by 28%, from 50 to 36 minutes per video.

| Method | AJ | <δ_avg | OA |
|---|---|---|---|
| Annotators without optical flow | 74.7 | 83.1 | 97.4 |
| Annotators with optical flow | **81.4** | **90.0** | 96.9 |

**Inter-annotator agreement** (DAVIS, 650 points re-annotated from scratch):
- **95.5% agreement on occlusion** and **92.5% on position** within 4 px.
- Mean difference between two independent annotators: **about 1.46 px** at 256×256.

These figures give an idea of the benchmark's **"human ceiling"**.

---

## 4. Evaluation protocol

### Resolution
Predictions are evaluated at **256×256** and metrics are measured **in pixels at that resolution**. The official code does a direct *resize* to 256×256, **without preserving the aspect ratio** and without cropping or padding. Full-resolution evaluation is allowed but forms a separate, non-comparable category.

### Query modes
| Mode | Definition | Frames evaluated (official code) |
|---|---|---|
| **Query strided** (paper default) | Every 5 frames, starting from frame 0, a query is created for **every visible point** in that frame. The same track can therefore be queried several times. | **All frames except the query frame**, including the **earlier** ones (tracking must also go backward in time) |
| **Query first** | One query per track, at the **first frame where the point is visible** | Only the frames **strictly after** the query |

The *first* mode is **harder**, because the query is on average further in time from the frames to predict.

| Dataset (TAP-Net) | AJ strided / first | <δ_avg strided / first | OA strided / first |
|---|---|---|---|
| Kinetics | 46.6 / 38.5 | 60.9 / 54.4 | 85.0 / 80.6 |
| DAVIS | 38.4 / 33.0 | 53.1 / 48.6 | 82.3 / 78.8 |
| RGB-Stacking | 59.9 / 53.5 | 72.8 / 68.1 | 90.4 / 86.3 |

> **For the project:** always state which mode was used. *Strided* and *first* numbers are not comparable with each other.

### Benchmark rules
- Train only on Kubric and use DAVIS for validation. Kinetics and RGB-Stacking are for testing only.
- The prediction for a query **must not depend on the other queries** in the batch. The README requires this, but the code does not check it.

---

## 5. Metrics

The paper defines the metrics in words only. The formulas below reproduce the official `compute_tapvid_metrics` code.

**Notation**, for one query and one evaluated frame:
- `p̂`: predicted position; `p`: ground-truth position;
- `v`: visible in the GT; `v̂`: predicted visible;
- `E`: set of evaluated frames, which depends on the query mode (section 4).

The thresholds are **δ ∈ {1, 2, 4, 8, 16} pixels** (at 256×256), i.e. δ^x = 2^x for x = 0…4. The comparison is **strict**: `‖p̂ − p‖² < δ²`.

### 5.1 Occlusion Accuracy (OA)
Classification accuracy of the visibility flag over all evaluated frames:

$$\text{OA} = \frac{\big|\{\, \hat v = v \,\}\big|}{|E|}$$

In Table 3 of the paper the column is called "OA", while the caption says "AO". It is the same metric.

### 5.2 Position accuracy `<δ^x` and `<δ_avg`
The fraction of **GT-visible** points predicted within δ pixels, similar to PCK. It **ignores** the occlusion prediction: only position counts.

$$<\!\delta = \frac{\big|\{\, v \wedge \|\hat p - p\| < \delta \,\}\big|}{\big|\{\, v \,\}\big|}
\qquad
<\!\delta_{avg} = \frac{1}{5}\sum_{\delta \in \{1,2,4,8,16\}} <\!\delta$$

### 5.3 Jaccard at threshold δ and Average Jaccard (AJ)
This metric evaluates **position and occlusion together**:
- **TP**: point visible in the GT, predicted visible and within δ.
- **FP**: point predicted visible, but occluded in the GT **or** beyond δ.
- **FN**: point visible in the GT, but predicted occluded **or** beyond δ.

$$J_\delta = \frac{TP}{TP + FP + FN}
\qquad
\text{AJ} = \frac{1}{5}\sum_{\delta \in \{1,2,4,8,16\}} J_\delta$$

**Code detail.** The denominator is computed as `#GT_visible + FP`, because `TP + FN = #GT_visible`. As a result, a visible point that is predicted visible but **far away** is counted **twice**: once as FP and once as FN. Declaring a badly localised point visible is therefore penalised more than declaring it occluded.

How the metrics fit together:
- **AJ** is the main metric and rewards getting both position and visibility right.
- **<δ_avg** measures localisation precision only.
- **OA** measures visibility estimation only.

### 5.4 Aggregation
For each **video**, numerator and denominator are summed over all queries and all evaluated frames, giving one ratio per video. The final benchmark metric is the **simple mean over videos**, multiplied by 100.

---

## 6. The proposed baseline: TAP-Net

It is the first end-to-end model for TAP. It is built on a **cost volume** and is trained **only on Kubric**.

### Architecture
1. **Backbone**: a **TSM-ResNet-18** applied frame by frame. The Temporal Shift Module is active only in the first two layers; both a purely per-frame version and a full-TSM version performed worse. Output: a feature map with 256 channels.
2. **Query feature**: `F_q` is obtained by bilinear interpolation of the feature map at `(x_q, y_q, t_q)`.
3. **Cost volume**: for each frame `t` and position `(i, j)`:

   $$C_{q,i,j,t} = \text{ReLU}\big(F_q^\top F_{i,j,t}\big)$$

4. **Head**, applied independently to each frame, after a 3×3 Conv with 16 channels and ReLU:
   - **Occlusion**: 3×3 Conv stride 2 (32 channels), average pooling, Linear (16), ReLU, Linear, producing **a single logit**.
   - **Position**: 3×3 Conv with 1 channel, spatial softmax `S`, then a **local soft-argmax**: take the argmax and compute the weighted mean of the grid coordinates only within a radius τ (typically 5 cells):

   $$\hat p_{q,t} = \frac{\sum_{i,j} \mathbb{1}\big(\|(\hat\imath,\hat\jmath)-(i,j)\|<\tau\big)\, S_{q,i,j,t}\, G_{i,j}}{\sum_{i,j} \mathbb{1}\big(\|(\hat\imath,\hat\jmath)-(i,j)\|<\tau\big)\, S_{q,i,j,t}}$$

   According to the authors, the soft-argmax forces the network to do **matching** rather than memorising motion patterns.

### Loss
$$\mathcal{L} = \sum_t (1 - o_t)\, L_H(\hat p_t, p_t) \;-\; \lambda \big[\, o_t \log \hat o_t + (1-o_t)\log(1-\hat o_t) \,\big]$$

- `L_H` is the **Huber loss**, applied only to visible frames, on coordinates rescaled to [−1, 1]. The Huber threshold is 1/32, which corresponds to about 4 px at 256×256.
- The second term is a **binary cross-entropy** on occlusion, with **λ = 100**, to compensate for the much smaller scale of the Huber term.

### Training
- 64 TPU-v3 cores, 4 videos per core, **50,000 steps**, about 24 h per run.
- Adam(W) with β1 = 0.9 and β2 = 0.95, weight decay 1e-2, peak LR 2e-3 with a cosine schedule and 5,000 warmup steps.
- Hyperparameters were chosen by watching transfer to DAVIS.

### Ablation (Kinetics, query strided)
| Variant | AJ | <δ_avg | OA |
|---|---|---|---|
| **Full model** | **46.6** | **60.9** | 85.0 |
| ResNet-18 without TSM | 46.0 | 60.7 | 85.8 |
| TSM on all layers | 45.4 | 60.1 | 83.7 |
| Without soft-argmax | 45.8 | 59.0 | 84.6 |

---

## 7. Compared baselines and results

### Methods
- **COTR**: correspondence transformer trained on MegaDepth. It pairs the query frame with every other frame; occlusion is estimated by cycle-consistency (occluded if the round trip lands more than 48 px away). It is slow, about 1 s per frame pair, so on Kinetics it was evaluated only on a subset.
- **Kubric-VFS-Like**: contrastive features inspired by VFS, trained on Kubric. Dot product with the query, then soft-argmax; occlusion via cycle-consistency.
- **RAFT**: optical flow integrated frame by frame, with bilinear interpolation. Points that leave the frame are marked occluded. It has **no recovery mechanism**, so drift accumulates.
- **PIPs**: works on chained 8-frame chunks, forward and backward, with an occlusion threshold of 0.5. It is very slow (over 30 minutes for a 250-frame video), so on Kinetics it was evaluated on 167 videos.

### Main results (Table 3, query strided, 256×256)

| Method | Kinetics AJ / <δ_avg / OA | Kubric AJ / <δ_avg / OA | DAVIS AJ / <δ_avg / OA | RGB-Stacking AJ / <δ_avg / OA |
|---|---|---|---|---|
| COTR | 19.0* / 38.8* / 57.4* | 40.1 / 60.7 / 78.5 | 35.4 / 51.3 / 80.2 | 6.8 / 13.5 / 79.1 |
| Kubric-VFS-Like | 40.5 / 59.0 / 80.0 | 51.9 / 69.8 / 84.6 | 33.1 / 48.5 / 79.4 | 57.9 / 72.6 / **91.9** |
| RAFT | 34.5 / 52.5 / 79.7 | 41.2 / 58.2 / 86.4 | 30.0 / 46.3 / 79.6 | 44.0 / 58.6 / 90.4 |
| PIPs | 35.1 / 54.8 / 77.1 | 59.1 / 74.8 / 88.6 | **42.0 / 59.4** / 82.1 | 37.3 / 51.0 / 91.6 |
| **TAP-Net** | **46.6 / 60.9 / 85.0** | **65.4 / 77.7 / 93.0** | 38.4 / 53.1 / **82.3** | **59.9 / 72.8** / 90.4 |

\* = evaluated on a random subset of Kinetics, because the method was too slow for the full dataset.

### Authors' conclusions
- TAP-Net clearly beats the earlier baselines and is competitive with PIPs.
- **PIPs is best on DAVIS** in AJ and <δ_avg, but does poorly on Kinetics and RGB-Stacking. The explanation is that PIPs is **online**: it searches for the point near its last estimate, so it fails on occlusions longer than 8 frames and on scene cuts, which are common in YouTube videos.
- PIPs on full-resolution DAVIS (1080p) goes from AJ 42.0 to 48.6. The comparison is not fair, because full resolution is a separate category.
- **JHMDB** (pose tracking): fine-tuning TAP-Net on Kinetics also improves JHMDB, while fine-tuning on JHMDB hurts all other datasets badly. The authors consider the JHMDB task ill-posed, because occluded joints are annotated too.

---

## 8. Stated limitations

- It does not handle **liquids, gases or transparent objects**, nor in general points that cannot be identified from a single pixel.
- The real annotations are not perfect: annotators stick to textured points and make occasional mistakes.
- The real data is intended **for evaluation only**, not for training.
- Some queries can be **ambiguous**, for example near occlusion boundaries or behind translucent objects.
- Performance on Kubric may **not correlate** with performance on real data (domain overfitting).
- RGB-Stacking is very hard for appearance-based methods, because of the textureless, symmetric objects.
- Full-resolution evaluation is not comparable with the standard 256×256 evaluation.

---

## 9. Practical notes for the project (from the README and the official code)

- **Download**: the pickle files are at `storage.googleapis.com/dm-tapnet/`: `tapvid_davis.zip`, `tapvid_rgb_stacking.zip` and `tapvid_kinetics.zip`. The last one contains only the CSV labels: the videos must be downloaded from Kinetics-700-2020 and processed with `generate_tapvid.py`.
- **DAVIS format**: a dict `{video_name: {...}}`. The code reads the keys `'video'` (uint8 `[T, H, W, 3]`), `'points'` (float32 `[N, T, 2]` as **`[x, y]` normalised to [0, 1]**) and `'occluded'` (bool `[N, T]`). The README uses different names ("frames", "occlusions"): trust the code. RGB-Stacking has the same format, but as a list instead of a dict.
- **Watch the coordinate order**: queries are **`[t, y, x]`**, while tracks are **`[x, y]`**.
- **Official code pipeline**:
  1. resize frames to 256×256 and normalise pixels to [−1, 1];
  2. scale the normalised points by (W, H), which puts them **in pixels at 256×256**;
  3. build the queries with `sample_queries_first` / `sample_queries_strided` (stride 5);
  4. compute the metrics with `compute_tapvid_metrics(query_points, gt_occluded, gt_tracks, pred_occluded, pred_tracks, query_mode)`.
- The `evaluation_datasets.py` module depends only on numpy: it is best to **reuse `compute_tapvid_metrics` directly** to get numbers comparable with the literature (project Q6: AJ, <δ_avg, OA).
- **Consequence for methods that do not estimate occlusion** (e.g. plain LK or DINOv3 matching): if they always predict "visible", OA equals the fraction of visible points, and badly localised points lower AJ twice (FP + FN). It is therefore worth adding a visibility criterion, for example a threshold on feature similarity or a forward-backward check.

---

## 10. Unclear or inconsistent points in the sources

- **Number of Kinetics videos**: 1,189 in the paper, "1000" in the README. It depends on which videos are still available on YouTube.
- The mapping δ^x = 2^x px is implied by the appendix examples (δ0 = 1 px, δ1 = 2 px) and confirmed by the code (`[1, 2, 4, 8, 16]`), but the paper text never states it.
- The docstrings of `sample_queries_*` talk about coordinates in [−1, 1], but the code works in pixels. The docstrings are outdated.
- The paper uses both "OA" and "AO" for the same metric.
- The pixel-centre vs pixel-corner convention is not stated. The code scales by W and H (not W−1 and H−1), which suggests continuous coordinates *(inference)*.
