# D4RT: Efficiently Reconstructing Dynamic Scenes One D4RT at a Time

> **Paper:** C. Zhang, G. Le Moing, S. Koppula, I. Rocco, L. Momeni, J. Xie, S. Sun, R. Sukthankar, J. K. Barral, R. Hadsell, Z. Ghahramani, A. Zisserman, J. Zhang, M. S. M. Sajjadi (Google DeepMind, UCL, Oxford). arXiv: [2512.08924](https://arxiv.org/abs/2512.08924) (v2, 10 December 2025). The project brief cites it as CVPR 2026.
> **Code:** the original code has not been released. The brief recommends **OpenD4RT**, [Lijiaxin0111/Open-d4rt](https://github.com/Lijiaxin0111/Open-d4rt), an **unofficial** PyTorch re-implementation that is "not affiliated with or endorsed by the original D4RT authors".
> **Sources for these notes:** the paper text (arXiv HTML v2), the OpenD4RT README, and its code: `src/model/{d4rt,encoder,query_embedding,decoder,heads}.py`, `infer_track_3d.py`, `src/eval/tasks.py`, `configs/model_effective.yaml`, plus the Hugging Face checkpoint page. Anything inferred rather than stated explicitly is marked *(inference)*.

---

## 1. The idea in one sentence

D4RT reconstructs a **dynamic scene (4D)** from a **monocular video** with **one encoder** that summarises the whole video into a scene representation `F`. A **lightweight decoder** is then **queried independently, point by point**. Each query asks:

> "**Where is**, at time `t_tgt`, the point I saw at pixel `(u, v)` of frame `t_src`, **expressed in the camera coordinate frame of time `t_cam`**?"

By choosing the query appropriately, the same interface gives depth, point clouds, camera pose and intrinsics, and 2D/3D point tracking (including dense tracking of every pixel). Because the queries are independent, the method is **very efficient**: only the queries you need are decoded, and they run in parallel.

---

## 2. Architecture

```
video (T frames, resized to SQUARE 256×256)  +  aspect-ratio token
   │  3D patchify 2×16×16 (time × height × width)
   ▼
ViT encoder (local per-frame attention alternated with global attention)  ──►  scene representation F
                                                                                   │ (memory)
query q = (u, v, t_src, t_tgt, t_cam)                                              │
   │  Fourier(u,v) + emb(t_src) + emb(t_tgt) + emb(t_cam) + 9×9 RGB patch around (u,v) in t_src
   ▼                                                                               ▼
query token ──► Decoder: 8 CROSS-attention blocks to F (NO attention between queries)
                   │
                   ▼
   heads: 3D point P ∈ ℝ³ (main)  +  2D position, visibility, displacement, normal, confidence (auxiliary)
```

### 2.1 Encoder
- A **ViT** with **interleaved attention**: **local** (within each frame) and **global** (across all frames). It is the same idea as VGGT's Alternating-Attention, but applied to video tokens.
- The final model is **ViT-g**: 40 layers, about 1B parameters, with **2×16×16 spatio-temporal patches** (2 frames × 16×16 pixels).
- The video is **resized to a square** (256×256). The original **aspect ratio** is passed as an **extra token**.
- **Initialisation from VideoMAE (v2)** makes a big difference (see the ablation in section 6.4).
- The output is the global representation `F`, computed **once** per video.

### 2.2 Query and its embedding
A query is `q = (u, v, t_src, t_tgt, t_cam)`:

| Component | Meaning |
|---|---|
| `(u, v) ∈ [0,1]²` | Normalised pixel coordinates of the point |
| `t_src` | Frame where the point is observed |
| `t_tgt` | Time at which we want to know **where the point is** |
| `t_cam` | Frame whose **camera coordinate system** the answer is expressed in |

The query token is the **sum** of four parts:
1. **Fourier features** of `(u, v)`. In OpenD4RT: 8 bands plus the input itself, 34 dimensions, followed by a linear layer.
2. Three **learned discrete embeddings** for `t_src`, `t_tgt` and `t_cam`. In OpenD4RT these are `nn.Embedding(48, hidden)` tables, one per time index.
3. A **local 9×9 RGB patch** around `(u, v)` in frame `t_src`. In OpenD4RT it is extracted with `grid_sample` (243 dimensions) and passed through an MLP. According to the paper this patch gives a **large gain**: patch sizes of 9–12 work best, and without it the ATE on Sintel goes from 0.091 to 0.173.

The sum then goes through a LayerNorm.

### 2.3 Decoder
- It has **8 blocks of cross-attention only** toward `F`, with about 144M parameters.
- **Queries do not see each other.** The paper reports that adding self-attention between queries causes **large drops** in performance. Independence is what makes it possible to decode an arbitrary number of queries, in chunks, in parallel.

### 2.4 Output heads
- **Main output**: `P = D(q, F) ∈ ℝ³`, the **3D position** of the point (`u, v, t_src`) **at time `t_tgt`**, in the **camera frame of `t_cam`**.
- **Auxiliary heads** (they help training): 2D position `uv`, **visibility** (logit), **displacement** (3D motion), **normal**, and **confidence** `c`.

---

## 3. How each task is obtained by choosing the query

| Task | Query | Procedure |
|---|---|---|
| **Depth** of frame `i` | `t_src = t_tgt = t_cam = i`, all pixels | Take the `z` component of `P` |
| **Point cloud** in a common frame | All pixels of every frame, `t_tgt = t_src`, **fixed `t_cam`** | Every point ends up in the same camera frame |
| **3D tracking** | Fixed `(u, v, t_src)`, varying `t_tgt` | With `t_cam = t_tgt` the track is in the camera frame of each frame (as in TAPVid-3D). With a fixed `t_cam` it is in a common frame (world tracking) |
| **2D tracking** | As for 3D tracking | Use the **auxiliary 2D head** (`uv`) or project `P` with the intrinsics *(the paper does not detail this explicitly)* |
| **Camera pose** between frames `i` and `j` | A grid `(h × w)` of points of frame `i`, decoded twice: `(u_k, v_k, i, i, i)` and `(u_k, v_k, i, i, j)` | The same 3D points expressed in two camera frames, followed by **Umeyama** (rigid transform) |
| **Intrinsics** | Points with `t_src = t_tgt = t_cam` | With the principal point at `(0.5, 0.5)`: `f_x = p_z (u − 0.5) / p_x` and `f_y = p_z (v − 0.5) / p_y`, then the **median** over the points |
| **Dense tracking** (all pixels) | Algorithm 1 with an **occupancy grid** | It avoids re-tracking pixels already covered by existing tracks, for a 5–15× speedup |

---

## 4. Training

### 4.1 Loss
The loss is averaged over the `N` queries:

$$\mathcal{L} = \lambda_{3D}\mathcal{L}_{3D} + \lambda_{2D}\mathcal{L}_{2D} + \lambda_{vis}\mathcal{L}_{vis} + \lambda_{disp}\mathcal{L}_{disp} + \lambda_{conf}\mathcal{L}_{conf} + \lambda_{normal}\mathcal{L}_{normal}$$

| Term | Form | Weight |
|---|---|---|
| 3D point | L1 on **normalised** points: normalised by mean depth, then the transform `sign(x)·log(1+|x|)` | 1.0 |
| 2D position | auxiliary | 0.1 |
| Visibility | binary cross-entropy | 0.1 |
| Displacement | auxiliary | 0.1 |
| Confidence | the 3D error weighted by `c`, plus a `−log c` term | 0.2 |
| Normal | cosine | 0.5 |

**Consequence of the normalisation:** like VGGT, D4RT reasons **up to scale** *(inference from the normalisation)*.

### 4.2 Setup
- **Optimiser**: AdamW with weight decay 0.03; warmup of 2,500 steps up to LR 1e-4, then cosine decay to 1e-6; gradient clipping at 10.
- **Clips**: **48 frames**, **256×256**, **2,048 queries** per example.
- **Query sampling**:
  - 30% near edges (found with a Sobel filter);
  - `t_tgt = t_cam` with probability 0.4.
- **Augmentation**: colour jitter, frame drop (p = 0.2), blur (p = 0.4), crop with scale 0.3–1.0, zoom (p = 0.05).
- **Data**: BlendedMVS, Co3Dv2, Dynamic Replica, **Kubric**, MVS-Synth, **PointOdyssey**, ScanNet++, ScanNet, TartanAir, Virtual KITTI and **Waymo Open**.
  - **Note:** Waymo Open is the source of TAPVid-3D's DriveTrack, and Kubric is TAP-Vid's synthetic set *(potential train/test overlap to mention)*.
- **Compute**: **500K steps**, batch 1, **64 TPUs**, just over 2 days. The ablations use 300K iterations with batch 16.

---

## 5. Efficiency

- The encoder runs **once**. After that the cost is proportional only to the **number of queries** you need, and they are decoded in parallel because they are independent.
- **Pose estimation**: over 200 FPS on an A100. The paper claims it is "**9× faster than VGGT, 100× faster than MegaSaM**".
- **Table 3**: the maximum number of full-video tracks that can be computed while sustaining a given FPS.

| Method | 60 FPS | 24 FPS | 10 FPS | 1 FPS |
|---|---|---|---|---|
| DELTA | 0 | 5 | 408 | 5,770 |
| SpatialTrackerV2 | 29 | 84 | 219 | 2,290 |
| **D4RT** | **550** | **1,570** | **3,890** | **40,180** |

The text speaks of an 18–300× speedup, but the "300×" cannot be derived from the table: 40,180 / 2,290 ≈ 17.5.

---

## 6. Results

### 6.1 3D tracking on TAPVid-3D (Table 4)
Values are in [0, 1], not percentages. The paper reports two settings: **without** and **with GT intrinsics**.

| Setting | DriveTrack AJ / APD / OA | ADT AJ / APD / OA | PStudio AJ / APD / OA |
|---|---|---|---|
| Camera coords, **without** GT intrinsics | 0.257 / 0.345 / 0.875 | 0.240 / 0.319 / 0.926 | 0.138 / 0.186 / 0.897 |
| Camera coords, **with** GT intrinsics | 0.304 / 0.410 / 0.875 | 0.307 / 0.408 / 0.926 | 0.372 / 0.498 / 0.897 |

| World coordinates | DriveTrack APD / L1 | ADT APD / L1 |
|---|---|---|
| Without GT intrinsics | 0.373 / 0.020 | 0.319 / 0.096 |
| With GT intrinsics | 0.470 / 0.017 | 0.398 / 0.093 |

D4RT is **not the best everywhere**:
- Without GT intrinsics, **SpatialTrackerV2** is better on ADT: AJ 0.260 vs 0.240, APD 0.342 vs 0.319, and world APD 0.336 vs 0.319.
- **CoTracker3 + VGGT** has a higher OA on ADT: 0.937 vs 0.926.

### 6.2 Depth and point clouds (Table 5)
| Method | Point cloud L1 Sintel / ScanNet | AbsRel Sintel (S / SS) | ScanNet | KITTI | Bonn |
|---|---|---|---|---|---|
| π³ | 1.139 / 0.030 | 0.241 / 0.163 | 0.021 / 0.019 | 0.055 / 0.053 | **0.033 / 0.032** |
| **D4RT** | **0.768 / 0.028** | **0.171 / 0.148** | **0.020 / 0.018** | 0.055 / **0.051** | 0.036 / 0.036 |

The paper's Table 5 also includes MegaSaM, VGGT, MapAnything and SpatialTrackerV2. D4RT is **not the best on Bonn**.

### 6.3 Camera pose (Table 6)
| | Sintel ATE / RPE-T / RPE-R | ScanNet ATE / RPE-T / RPE-R | Pose AUC |
|---|---|---|---|
| **D4RT** | 0.065 / 0.024 / 0.126 | 0.014 / 0.010 / 0.302 | **83.5** |

The pose AUC of the other methods: π³ 78.7, SpatialTrackerV2 75.7, MegaSaM 71.0, **VGGT 70.2**, MapAnything 68.7. π³ is better on ScanNet RPE-R (0.291). Which dataset the AUC column refers to is not clear from the extracted text (probably RealEstate10K).

### 6.4 Ablations (Sintel: AbsRel S, AbsRel SS, ATE, RPE-T, RPE-R; lower is better)
| Ablation | Values |
|---|---|
| **Without** the local RGB patch | 0.366 / 0.306 / 0.173 / 0.031 / 0.262 |
| **With** the local RGB patch | 0.302 / 0.257 / **0.091** / 0.028 / 0.245 |
| Backbone ViT-B | 0.319 / 0.232 / 0.145 / 0.034 / 0.266 |
| Backbone ViT-L | 0.256 / 0.214 / 0.073 / 0.027 / 0.191 |
| Backbone ViT-H | 0.226 / 0.173 / 0.070 / 0.028 / 0.186 |
| Backbone ViT-g | **0.191 / 0.168** / 0.078 / **0.026 / 0.160** |
| **No** initialisation | 0.738 / 0.520 / 0.334 / 0.139 / 1.126 |
| VideoMAE initialisation | 0.302 / 0.257 / 0.091 / 0.028 / 0.245 |

- The **auxiliary losses** (2D, normal, displacement, visibility, confidence) each have a measurable effect. According to the authors they introduce a "slight trade-off between depth and camera pose".
- **Long videos** (Appendix B): KITTI is split into chunks aligned with Sim(3) Umeyama, without loop closure. The paper reports a better ATE than VGGT and π³ on sequence 00, but gives no numbers.

### 6.5 2D tracking on TAP-Vid
The paper **does not report** results on TAP-Vid (AJ, <δ_avg, OA). For the project, **D4RT's 2D tracking has to be built and evaluated by you** (project Q3 and extension 2).

---

## 7. Limitations

The paper **has no explicit limitations section**. The only stated trade-offs are:
- the auxiliary losses introduce a slight trade-off between depth and camera pose;
- on long sequences there is no loop closure, so they only test "raw precision".

Limitations that follow from the design *(inference)*:
- low input resolution (256×256 square, with distortion for non-square videos);
- a fixed clip length (48 frames, set by the size of the timestep embeddings);
- a scale that is not guaranteed to be metric.

---

## 8. OpenD4RT (the re-implementation to use for the project)

### 8.1 What it contains
- It is an unofficial PyTorch re-implementation (GitHub user Lijiaxin0111, SII / RHOS Team), with an **Apache-2.0** licence.
- **Checkpoints** are on Hugging Face (`Lijiaxin0111/OpenD4RT`, folder `checkpoints/`), about **27.9 GB in total**. Each folder contains `opend4rt.ckpt` and `model.yaml`.

| Checkpoint | Frames | Training data |
|---|---|---|
| `OpenD4RT_32CLIP_9Dataset_NoAUG` | 32 | 9 mixed datasets |
| `OpenD4RT_48CLIP_9Mix_NoCropAUG` | 48 | 9 mixed datasets |

- The **9 datasets** are PointOdyssey, Dynamic Replica, Kubric, TartanAir, Virtual KITTI 2, ScanNet, BlendedMVS, CO3D and MVS-Synth. Compared with the paper they **lack ScanNet++ and Waymo Open**.

### 8.2 Model in the code (`src/model/`)
`D4RTModel` = `VideoPatchTransformerEncoder` + `QueryEmbedder` + `IndependentQueryDecoder` + `D4RTHeads`.

**Encoder**
- Conv3d patchify with kernel = stride `(2, 16, 16)` and sinusoidal positional embeddings.
- ViT-g: hidden size 1408, **40 layers**, 16 heads. Attention is local on even blocks and global on odd blocks.
- `max_tokens = 6144`, with adaptive pooling beyond that. At 48×256×256 the token count is exactly 24·16·16 = 6144.
- Initialised from VideoMAE2 ViT-g.

**Query embedder**
- Fourier features (8 bands, 34 dimensions);
- three `nn.Embedding(48, hidden)` tables for `t_src`, `t_tgt` and `t_cam`;
- a 9×9 RGB patch (243 dimensions) passed through an MLP;
- the parts are summed, then a LayerNorm is applied.

**Decoder**
- 8 cross-attention-only blocks, hidden size 1280, 16 heads.
- `memory_proj` projects from 1408 to 1280.

**Heads**: all linear. `xyz_3d` (3), `uv_2d` (2), `visibility` (1, logit), `displacement` (3), `normal` (3) and `confidence` (1). The confidence head has **no activation**.

### 8.3 Input and output
- **Input**: RGB uint8 frames `[T, H, W, 3]`. The caller resizes them to **256×256 square** and divides by 255 (no mean/std normalisation). The aspect ratio is passed as a separate token.
- **Clip length**: 48 frames. Longer videos are split into "anchor clips" that always include frame 0, or handled with a sliding window stitched together with Umeyama.
- **Queries**: `u, v` normalised to [0, 1]; `t_src` and `t_tgt` as 0-based indices. Each track is decoded **twice**:
  - with `t_cam = t_tgt`, giving `tracks_xyz_local` in the camera frame of each frame, **which is what TAPVid-3D needs**;
  - with `t_cam = 0`, giving `tracks_xyz_ref0` in the camera frame of frame 0.
- **Other outputs**:
  - `tracks_uv_norm`: the 2D track, read **directly from the `uv_2d` head**;
  - `tracks_visibility`: `sigmoid(logit) > 0.5`;
  - the visibility logits and the confidence.
- **Pose**: the config uses Umeyama on a 32×32 grid (`_umeyama_rigid` and `_umeyama_sim3` in `src/eval/tasks.py`).
- **Intrinsics**: `tasks.py` uses a median of `z·|u−cx| / |x|`, with the principal point in pixels `cx = 0.5(W−1)`. This is a slightly different formula from the paper.
- **Depth export**: not found in the files that were read.

### 8.4 Running, training and evaluating
- **Installation**: `conda env create -f environment.yml`, or `pip install -r requirements.txt`. The Viser demo needs `ffmpeg`.
- **There is no generic "video → tracks" command.** `infer_track_3d.py` is a helper module (`_infer_tracks`, …). The real entry point is the evaluation on **WorldTrack**, the repo's own benchmark:
  ```
  python eval_track3d_in_worldtrack.py --model-config $EXP/model.yaml --ckpt-path $EXP/opend4rt.ckpt \
      --data-root data/worldtrack_release --subsets adt_mini,po_mini,pstudio_mini,ds_mini \
      --num-frames 64 --query-chunk-size 4096 --device cuda --save-per-sequence
  ```
- **Demo**: `run_build_worldtrack_demo.sh`, then `vis/serve_demo_viser.py`.
- **Training**: `train.py` plus a torchrun script for 8 GPUs, which needs `VIDEOMAE2_CKPT`. The config `train_effective.yaml` uses:
  - 30K steps, LR 4e-6 → 4e-7;
  - a hard-query ratio of 0.2;
  - initialisation from the 32-frame checkpoint, with interpolated timestep embeddings.

  The paper, by comparison, trains for 500K steps on 64 TPUs.
- **Repo results** (WorldTrack, APD / EPE, world coordinates; these are **not** TAPVid-3D metrics):

| Checkpoint | adt_mini | po_mini | pstudio_mini | ds_mini |
|---|---|---|---|---|
| 32CLIP | 0.6993 / 0.2964 | 0.6603 / 0.3397 | 0.7863 / 0.1811 | 0.7266 / 0.2944 |
| 48CLIP (64 frames) | 0.7220 / 0.2758 | 0.6799 / 0.3178 | 0.7960 / 0.1753 | 0.7248 / 0.2959 |

- **Differences from the paper**:
  - different data (no ScanNet++ or Waymo);
  - much shorter training;
  - crop and colour augmentation turned off in the 48-frame config;
  - confidence head without an activation;
  - a different intrinsics formula.

  The repo publishes **no** numbers on depth, pose, TAP-Vid or TAPVid-3D.

---

## 9. Practical notes for the project

- **3D tracking on TAPVid-3D** (D4RT's natural task, project Q9 and Q10):
  - Use `tracks_xyz_local` (`t_cam = t_tgt`), which matches the TAPVid-3D convention: **camera frame of each frame**.
  - Queries: from `queries_xyt` = `(x, y, t)` in pixels, compute `u = x/W` and `v = y/H`, and set `t_src = t`.
  - Then evaluate with the official metrics (median scaling).
  - Watch out for the **48-frame limit**: ADT clips have 300 frames and DriveTrack clips up to 300, so long clips must be split into chunks or subsampled *(inference)*.
- **2D tracking on TAP-Vid** (project Q3; extension 2 of the brief):
  - **Option A**: read the `uv_2d` head directly.
  - **Option B**: project `tracks_xyz_local` with the estimated intrinsics (or the median ones from `tasks.py`).
  - Comparing the two options is an interesting experiment in itself *(inference)*.
  - For visibility, use `sigmoid(vis) > 0.5`, or tune the threshold.
  - TAP-Vid is already 256×256, which matches D4RT's input. But Kinetics and RGB-Stacking have 250 frames, compared with the model's 48.
  - D4RT accepts **any `t_src`**, so unlike VGGT it does not require the query to be in frame 0.
- **Expected flaws** (useful for Q1):
  - the low input resolution (256 square), which hurts sub-pixel precision;
  - the short clip length (32/48 frames), which forces chunking and stitching on long videos;
  - the open checkpoints are trained less than in the paper;
  - the 2D head is only auxiliary (weight 0.1 in the loss).
- **Colab memory** *(inference)*: the ViT-g encoder (about 1B parameters) needs a lot of VRAM even at inference. Use fp16/bf16, and the 27.9 GB of checkpoints will not all fit on the Colab disk. Download only the folder you need, for example the 48-frame one.
- **Potential overlap with the benchmarks**: both the paper and OpenD4RT train on Kubric. The paper also uses Waymo Open (the source of DriveTrack). This is worth mentioning in the report.

---

## 10. Unclear or inconsistent points in the sources

1. **Backbone**: the final model is ViT-g, but the ablations use ViT-L by default. The ViT-L row in Table 9 does not match the default rows of Tables 7 and 8. One passage of the paper mentions "ViT-L backbone with 66 decoder layers", whereas 8 layers are stated everywhere else.
2. **Sintel numbers**: ViT-g in Table 9 (0.191 / 0.168) does not match D4RT in Table 5 (0.171 / 0.148).
3. **Iterations**: 500K steps in Section 4, 300K iterations in the ablations.
4. **Speedup**: "18–300×" in the text, but at most about 17.5× can be derived from Table 3.
5. **TAPVid-3D scaling**: the paper's Table 4 does not say clearly which scaling it uses. Its values (AJ about 0.24–0.37) are well above those of the TAPVid-3D paper with median scaling (best about 0.09). This suggests a different protocol or scaling: check it before comparing numbers *(inference)*.
6. **OpenD4RT**: the README's TODO list is not up to date relative to the news that the training code has been released. The `NoAUG` checkpoint name does not match the README, which says "color aug".
7. **Not read**: the project page d4rt-paper.github.io, OpenD4RT's `docs/training.md`, the losses, the data loaders and `eval_track3d_in_worldtrack.py`.
