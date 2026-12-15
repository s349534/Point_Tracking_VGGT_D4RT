# VGGT: Visual Geometry Grounded Transformer

> **Paper:** J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, D. Novotny (Oxford VGG, Meta AI). *CVPR 2025, Best Paper.* arXiv: [2503.11651](https://arxiv.org/abs/2503.11651).
> **Code:** [facebookresearch/vggt](https://github.com/facebookresearch/vggt). This is the link given in the project brief.
> **Sources for these notes:** the repo README, the paper text (arXiv HTML), and the code `vggt/models/vggt.py`, `vggt/models/aggregator.py`, `vggt/heads/track_head.py`, `vggt/heads/track_modules/base_track_predictor.py`, `vggt/utils/load_fn.py`, and `training/README.md`. Anything inferred rather than stated explicitly is marked *(inference)*.

---

## 1. The idea in one sentence

VGGT is a **single feed-forward transformer**, about 1.2B parameters, that takes **from 1 to hundreds of images** of a scene. In a single pass of about 0.2 s, and **without iterative optimisation**, it predicts all the main 3D quantities:
- **camera parameters** (extrinsics and intrinsics);
- **depth maps**;
- **point maps**;
- **features for point tracking**.

It replaces pipelines such as SfM/MVS (COLMAP) or DUSt3R/MASt3R, which need global optimisation afterwards. Optionally, its outputs can be refined with **bundle adjustment**.

---

## 2. Problem formulation

**Input**: a sequence of `N` RGB images `(I_1, …, I_N)` of the same scene.

**Output**: a function `f` that, for each frame `i`, produces:

| Output | Dimension | Content |
|---|---|---|
| Camera `g_i` | ℝ⁹ = `[q, t, f]` | rotation quaternion `q` (4), translation `t` (3), field of view `f` (2). The principal point is assumed to be at the image centre |
| Depth map `D_i` | `H × W` | depth for each pixel |
| Point map `P_i` | `H × W × 3` | 3D point for each pixel, **in the coordinate frame of the first camera** |
| Tracking features `T_i` | `C × H × W` | dense features used by the point tracker |

Key points of the formulation:
- **The first frame is the reference.** Its extrinsics are the identity, and all point maps are expressed in its frame. The network is **permutation-equivariant for all frames except the first**.
- **Over-complete prediction.** Some outputs are redundant: the point map could be derived from depth plus cameras. Predicting them all anyway **improves accuracy** (see the ablations). At inference the authors obtain **better point clouds from depth + cameras** than from the point map head.
- **Tracking** is done by a separate module `T`, which takes query points and tracking features. It is **trained jointly** with the rest of the network.

---

## 3. Architecture

```
images (N×3×H×W, longer side 518)
   │  DINOv2 ViT-L/14 patchify (patch 14)
   ▼
patch tokens per frame  +  1 camera token  +  4 register tokens
   │  (the first frame has DIFFERENT learnable tokens from the others)
   ▼
Aggregator: L = 24 × [frame-wise self-attn → global self-attn]   (Alternating-Attention)
   │
   ├── camera token ──► Camera head (4 self-attn layers + linear) ──► g_i (9-dim)
   └── patch tokens (from blocks 4, 11, 17, 23) ──► DPT head ──► depth + σ, point map + σ, tracking features
                                                                    │
                                                         Tracking head (CoTracker2-style)
```

### 3.1 Tokenisation
- Each image is split into **14×14 patches** with **DINOv2 ViT-L/14** (with registers). In the code: `patch_embed="dinov2_vitl14_reg"`, `img_size=518`.
- Each frame gets **1 camera token** and **4 register tokens**. The first frame uses **learnable tokens distinct** from those of the other frames, so the network knows which frame is the reference.

### 3.2 Alternating-Attention (AA)
This is the core of the model. Each of the **24 blocks** alternates two attention types:
1. **Frame-wise self-attention**: each frame attends only to its own tokens. This normalises the per-image representation.
2. **Global self-attention**: the tokens of all frames attend to each other. This integrates information across views.

Further details:
- Dimension 1024, 16 heads, QK-Norm, LayerScale initialised to 0.01.
- There is **no cross-attention**: only self-attention.
- In the paper's ablation (ETH3D, overall error, lower is better), AA beats both alternatives:

| Variant | ETH3D Overall ↓ |
|---|---|
| Cross-attention | 1.061 |
| Global self-attention only | 0.827 |
| **Alternating-Attention** | **0.709** |

### 3.3 Prediction heads
- **Camera head**: takes the camera tokens, applies **4 self-attention layers** plus a linear layer, and outputs `g_i`.
- **DPT head**: takes the patch tokens from 4 intermediate blocks (4, 11, 17, 23) and produces dense features at full resolution. From these, 3×3 convolutions give:
  - **depth** with its **aleatoric uncertainty** `Σ^D`;
  - **point map** with its uncertainty `Σ^P`;
  - **tracking features** `T_i`.
- **Tracking head**: a **CoTracker2**-style architecture.
  1. The feature of each query point is sampled bilinearly from the query frame.
  2. It is correlated with the feature maps of all frames (correlation pyramid).
  3. Self-attention layers iteratively refine positions, visibility and confidence.

---

## 4. Training

### 4.1 Loss
$$\mathcal{L} = \mathcal{L}_{camera} + \mathcal{L}_{depth} + \mathcal{L}_{pmap} + \lambda\,\mathcal{L}_{track}, \qquad \lambda = 0.05$$

- **Camera**: $\mathcal{L}_{camera} = \sum_i \|\hat g_i - g_i\|_\epsilon$, with the Huber loss.
- **Depth**, weighted by the aleatoric uncertainty:

  $$\mathcal{L}_{depth} = \sum_i \|\Sigma^D_i \odot (\hat D_i - D_i)\| + \|\Sigma^D_i \odot (\nabla\hat D_i - \nabla D_i)\| - \alpha \log \Sigma^D_i$$

  The first term is the residual, the second is the residual on the **spatial gradients**, and the third prevents the trivial solution Σ → 0. The value of `α` is not stated in the text.
- **Point map**: the same form as the depth loss, with `P` and `Σ^P`.
- **Tracking**:

  $$\mathcal{L}_{track} = \sum_j \sum_i \|y_{j,i} - \hat y_{j,i}\|$$

  It is summed over queries `j` and frames `i`, plus a **binary cross-entropy on visibility**.

### 4.2 Ground-truth normalisation
- The GT is expressed in the first camera's frame and **normalised by the mean distance of the points from the origin**.
- The **predictions are NOT normalised**: the network has to learn the normalisation by itself.
- **Consequence:** VGGT's outputs are **up to scale**, not metric.

### 4.3 Data and setup
- **Training data**: a mix of real and synthetic datasets, including Co3Dv2, BlendMVS, DL3DV, MegaDepth, **Kubric**, WildRGB, ScanNet, HyperSim, Mapillary, Habitat, Replica, MVS-Synth, **PointOdyssey**, Virtual KITTI, Aria Synthetic Environments and **Aria Digital Twin**, plus synthetic assets.
  - **Note:** ADT is also one of the sources of TAPVid-3D *(potential train/test overlap to watch for)*.
- **Optimisation**:
  - AdamW, **160K iterations**, cosine schedule, peak LR 2e-4, 8K warmup steps.
  - **2–24 frames per scene**, 48 frames per batch.
  - Longer side 518, shorter side between 168 and 518 (multiple of 14), aspect ratio 0.33–1.0; colour augmentation.
  - Gradient clipping at 1.0, **bfloat16** and gradient checkpointing.
- **Compute**: **64 A100s for 9 days**.

### 4.4 Loss ablation (ETH3D Overall ↓)
| Variant | Overall |
|---|---|
| Without camera loss | 0.834 |
| Without depth loss | 0.727 |
| **Without track loss** | **0.790** |
| Full model | **0.709** |

The tracking loss **also improves the 3D geometry**: learning correspondences helps the reconstruction.

---

## 5. Results

### 5.1 Camera pose (AUC@30 ↑)
| Method | RealEstate10K | CO3Dv2 | Time |
|---|---|---|---|
| DUSt3R | 67.7 | 76.7 | |
| MASt3R | 76.4 | 81.8 | |
| VGGSfM v2 | 78.9 | 83.4 | |
| **VGGT (feed-forward)** | 85.3 | 88.2 | **~0.2 s** |
| **VGGT + BA** | **93.5** | **91.8** | ~1.8 s |

### 5.2 Multi-view depth (DTU, Overall ↓)
- VGGT: **0.382** (Acc 0.389, Comp 0.374), **without GT cameras**.
- DUSt3R: 1.741.
- GeoMVSNet: 0.295, but it uses the known cameras.

### 5.3 Point maps (ETH3D, Acc / Comp / Overall ↓)
| Method | Acc | Comp | Overall |
|---|---|---|---|
| DUSt3R | 1.167 | 0.842 | 1.005 |
| MASt3R | 0.968 | 0.684 | 0.826 |
| VGGT (point map head) | 0.901 | 0.518 | 0.709 |
| **VGGT (depth + camera)** | **0.873** | **0.482** | **0.677** |

### 5.4 Two-view matching (ScanNet-1500, AUC@5/10/20 ↑)
VGGT reaches **33.9 / 55.2 / 73.4**, above Roma (31.8 / 53.4 / 70.9) and DKM (29.4 / 50.7 / 68.3). It does so **without being trained specifically for two-view matching**.

### 5.5 Dynamic point tracking on TAP-Vid (the most relevant result for the project)
**Important:** this result **does not use VGGT's tracking head as is**. The authors take **CoTracker2**, **replace its backbone with VGGT's features**, and **fine-tune on Kubric**.

| Method | Kinetics AJ / δ_avg^vis / OA | RGB-Stacking AJ / δ_avg^vis / OA | DAVIS AJ / δ_avg^vis / OA |
|---|---|---|---|
| CoTracker | 49.6 / 64.3 / 83.3 | 67.4 / 78.9 / 85.2 | 61.8 / 76.1 / 88.3 |
| **CoTracker + VGGT** | **57.2 / 69.0 / 88.9** | **72.1 / 84.0 / 91.6** | **64.7 / 77.5 / 91.4** |

VGGT's features therefore **transfer well to dynamic scenes**, even though VGGT was trained mostly on static scenes.

### 5.6 Novel view synthesis (GSO, PSNR / SSIM / LPIPS)
- VGGT-NVS: 30.41 / 0.949 / 0.033, **without input cameras**, with 4 views and 20% of LVSM's data.
- LVSM: 31.71 / 0.957 / 0.027.

### 5.7 Runtime and memory (H100, FlashAttention-3, 336×518, backbone only)
| #Frames | Time | GPU memory |
|---|---|---|
| 1 | 0.04 s | 1.88 GB |
| 10 | 0.14 s | 3.63 GB |
| 50 | 1.04 s | 11.41 GB |
| 200 | 8.75 s | 40.63 GB |

The DPT head adds about 0.03 s and 0.2 GB **per frame**. Global attention makes memory grow with the total number of tokens.

---

## 6. Limitations stated by the authors

- It does not support **fisheye or panoramic** images.
- Performance drops with **extreme rotations** of the input images.
- It **fails with substantial non-rigid deformations**, because it was trained mostly on static scenes. The authors suggest **fine-tuning** for these cases.
- Memory grows with the number of frames, because of global attention.

---

## 7. Official code: practical use

### 7.1 Checkpoints and licences
| Checkpoint | Licence |
|---|---|
| `facebook/VGGT-1B` | CC-BY-NC 4.0 (**non-commercial**). Fine for a university project |
| `facebook/VGGT-1B-Commercial` | Gated licence that allows commercial use (except military) |

The code has its own licence ("VGGT License v1", Meta). The 500M and 200M versions have not been released.

### 7.2 Basic usage
```python
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

device = "cuda"
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)

images = load_and_preprocess_images(image_names).to(device)   # [S, 3, H, W] in [0, 1]
with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
    predictions = model(images)                                   # optional: query_points=...
extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
```
- **Colab dtype**: a T4 has compute capability 7.5, so it uses **float16**. An A100 or L4 (8.x) uses **bfloat16**.
- **Preprocessing** (`load_and_preprocess_images`):
  - `mode="crop"` (default): width 518, height rounded to a multiple of 14, and a **centre crop if the image is taller than wide**;
  - `mode="pad"`: 518×518 with white padding.
- Extrinsics follow the **OpenCV camera-from-world** convention (world = first camera).
- To get the point cloud, the README recommends `unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)` (depth + camera) rather than the point map head, because it is more accurate.

### 7.3 Outputs (`model(images, query_points)`)
| Key | Shape | Content |
|---|---|---|
| `pose_enc` | `[B, S, 9]` | Camera encoding (the last iteration; `pose_enc_list` has all of them) |
| `depth`, `depth_conf` | `[B, S, H, W, 1]`, `[B, S, H, W]` | Depth and confidence |
| `world_points`, `world_points_conf` | `[B, S, H, W, 3]`, `[B, S, H, W]` | Point map (first-camera frame) and confidence |
| `track` | `[B, S, N, 2]` | 2D tracks (the last refinement iteration) |
| `vis`, `conf` | `[B, S, N]` | Visibility and confidence (after the sigmoid) |

### 7.4 Tracking head: details from the code
- `TrackHead(..., iters=4, stride=2, corr_levels=7, corr_radius=4, hidden_size=384)`: it runs **4 refinement iterations** and returns the list of predictions for every iteration.
- `query_points` have shape `[N, 2]` or `[B, N, 2]`, in **`(x, y)` pixel coordinates of the preprocessed image** (the 518-wide tensor), **not the original image**. The output tracks are in the same coordinate system.
- **The query frame is always frame 0.** `base_track_predictor.py` hard-codes `fmaps[:, 0]` and `coords[:, 0]`, and the API has no argument to choose another frame. The paper says any frame could be used, but the released code does not support it.
- The released head comes from VGGT's training, which used **mostly static scenes**. The dynamic CoTracker2 + VGGT tracker from Table 5.5 **is not in the repo** (as far as could be checked).

### 7.5 Demos and fine-tuning
- **Demos**:
  - `demo_gradio.py`;
  - `demo_viser.py --image_folder ...` for 3D visualisation;
  - `demo_colmap.py --scene_dir ... [--use_ba]`, which exports in COLMAP format. With BA it uses VGGT's tracker, controlled by `--max_query_pts` (default 4096) and `--query_frame_num` (default 8).
- **Fine-tuning**: the `training/` folder contains a re-implementation of the training code, with a Co3D example.
  - The default config **freezes the aggregator** and trains only the camera and depth heads.
  - According to the training README, the tracking head "can slightly improve accuracy but is not necessary".
  - To avoid OOM errors there are `max_img_per_gpu` and `accum_steps`.

---

## 8. Practical notes for the project

- **2D tracking on TAP-Vid with VGGT** (project Q3):
  - The **query frame must be frame 0**. For TAP-Vid *query first* this means reordering the sequence so that it starts at the query frame. For *strided* mode, where queries are also tracked backward in time, one option is to run VGGT twice: on the frames from `t_q` onward, and on the reversed sequence up to `t_q` *(inference)*.
  - **Coordinates**: TAP-Vid works at 256×256, VGGT at 518 width (multiple of 14). The queries must be converted into the preprocessed image's coordinates, and the tracks converted back to 256×256 before the metrics. With `mode="crop"` on tall images, the centre crop can **cut off query points**. A direct resize to a size that is a multiple of 14 (for example 518×518) avoids the problem *(inference)*.
  - **Visibility**: the head returns `vis` and `conf`, both in [0, 1]. A threshold is needed to get TAP-Vid's binary flag (for example `vis > 0.5`, or `vis * conf`). The choice affects AJ and OA *(inference)*.
- **Memory on Colab**: a 250-frame Kinetics video goes beyond what a T4 can handle (200 frames already need about 40 GB on an H100). Possible solutions: subsample the frames, process in temporal chunks with overlap, or use smaller resolutions. Chunks change the reference frame, so the tracks have to be stitched together *(inference)*.
- **Expected flaws** (useful for the subset selection, Q1):
  - The released tracking head was trained mostly on **static scenes**, so **strong non-rigid deformations** are an obvious weak point (the authors say so explicitly).
  - Also problematic: extreme camera rotations and very long sequences.
- **3D tracking with VGGT** (project Q7): VGGT predicts depth, cameras and point maps **in the first camera's frame and up to scale**. To compare with TAPVid-3D, the 3D points must be brought into the **camera frame of each frame** using VGGT's extrinsics (`X_cam_t = R_t · X_world + t_t`). The global median scaling of TAPVid-3D compensates for the scale factor *(inference)*.
- **Possible train/test overlap**: VGGT was trained **also on Aria Digital Twin and Kubric**. ADT is one of the TAPVid-3D sources, and Kubric is TAP-Vid's synthetic training set. This is worth mentioning in the report when discussing results on ADT.

---

## 9. Unclear or inconsistent points in the sources

1. **Query frame**: the paper says any frame can be the query frame, but the released code hard-codes frame 0.
2. **Runtime with BA**: one passage of the paper mentions "around 22 seconds", while Tables 1 and 10 give about 1.8 s.
3. **Parameters**: about 1.2B in the paper, "1B" in the Hugging Face checkpoint name.
4. **CO3Dv2**: the README reports higher numbers (89.98 / 90.37, from updated checkpoints or protocol) than the paper's Table 1 (88.2).
5. The value of `α` in the uncertainty term of the loss is not stated in the text.
6. The dynamic tracker (CoTracker2 + VGGT, fine-tuned on Kubric) is not among the code that was checked.
