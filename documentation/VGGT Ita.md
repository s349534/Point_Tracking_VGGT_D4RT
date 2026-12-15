# VGGT: Visual Geometry Grounded Transformer

> **Paper:** J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, D. Novotny (Oxford VGG, Meta AI). *CVPR 2025, Best Paper.* arXiv: [2503.11651](https://arxiv.org/abs/2503.11651).
> **Codice:** [facebookresearch/vggt](https://github.com/facebookresearch/vggt). Questo è il link indicato nella traccia del progetto.
> **Fonti di queste note:** README del repo, testo del paper (arXiv HTML) e codice `vggt/models/vggt.py`, `vggt/models/aggregator.py`, `vggt/heads/track_head.py`, `vggt/heads/track_modules/base_track_predictor.py`, `vggt/utils/load_fn.py` e `training/README.md`. Le parti dedotte e non scritte esplicitamente sono segnalate con *(inferenza)*.

---

## 1. L'idea in una frase

VGGT è un **unico transformer feed-forward**, di circa 1,2 miliardi di parametri, che prende **da 1 a centinaia di immagini** di una scena. In un solo passaggio di circa 0,2 s, e **senza ottimizzazione iterativa**, predice tutte le principali grandezze 3D:
- **parametri di camera** (estrinseci e intrinseci);
- **depth map**;
- **point map**;
- **feature per il point tracking**.

Sostituisce pipeline come SfM/MVS (COLMAP) o DUSt3R/MASt3R, che richiedono un'ottimizzazione globale a posteriori. Opzionalmente le sue uscite si possono raffinare con un **bundle adjustment**.

---

## 2. Formulazione del problema

**Input**: una sequenza di `N` immagini RGB `(I_1, …, I_N)` della stessa scena.

**Output**: una funzione `f` che, per ogni frame `i`, produce:

| Output | Dimensione | Contenuto |
|---|---|---|
| Camera `g_i` | ℝ⁹ = `[q, t, f]` | quaternione di rotazione `q` (4), traslazione `t` (3), field of view `f` (2). Il punto principale si assume al centro dell'immagine |
| Depth map `D_i` | `H × W` | profondità per ogni pixel |
| Point map `P_i` | `H × W × 3` | punto 3D per ogni pixel, **nel sistema di riferimento della prima camera** |
| Tracking features `T_i` | `C × H × W` | feature dense usate dal tracker di punti |

Punti chiave della formulazione:
- **Il primo frame è il riferimento.** I suoi estrinseci sono l'identità e tutte le point map sono espresse nel suo sistema. La rete è **permutation-equivariant per tutti i frame tranne il primo**.
- **Predizione sovra-completa.** Alcune uscite sono ridondanti: la point map si potrebbe ricavare da depth più camere. Predirle tutte comunque **migliora l'accuratezza** (vedi ablation). In inferenza gli autori ottengono **nuvole di punti migliori da depth + camera** che dalla testa delle point map.
- **Il tracking** lo fa un modulo separato `T`, che riceve query point e tracking features. È **addestrato insieme** al resto della rete.

---

## 3. Architettura

```
immagini (N×3×H×W, lato lungo 518)
   │  DINOv2 ViT-L/14 patchify (patch 14)
   ▼
token di patch per frame  +  1 camera token  +  4 register token
   │  (il primo frame ha token apprendibili DIVERSI dagli altri)
   ▼
Aggregator: L = 24 × [frame-wise self-attn → global self-attn]   (Alternating-Attention)
   │
   ├── camera token ──► Camera head (4 layer self-attn + lineare) ──► g_i (9-dim)
   └── token di patch (dai blocchi 4, 11, 17, 23) ──► DPT head ──► depth + σ, point map + σ, tracking features
                                                                    │
                                                         Tracking head (stile CoTracker2)
```

### 3.1 Tokenizzazione
- Ogni immagine viene divisa in **patch 14×14** con **DINOv2 ViT-L/14** (con register). Nel codice: `patch_embed="dinov2_vitl14_reg"`, `img_size=518`.
- A ogni frame si aggiungono **1 camera token** e **4 register token**. Il primo frame usa **token apprendibili distinti** da quelli degli altri frame, così la rete sa qual è il frame di riferimento.

### 3.2 Alternating-Attention (AA)
È il cuore del modello. Ognuno dei **24 blocchi** alterna due tipi di attenzione:
1. **Frame-wise self-attention**: ogni frame guarda solo i propri token. Serve a normalizzare la rappresentazione della singola immagine.
2. **Global self-attention**: i token di tutti i frame si guardano tra loro. Serve a integrare l'informazione tra le viste.

Altri dettagli:
- Dimensione 1024, 16 teste, QK-Norm, LayerScale inizializzato a 0,01.
- **Non c'è cross-attention**: solo self-attention.
- Nell'ablation del paper (ETH3D, errore overall, più basso è meglio) l'AA batte entrambe le alternative:

| Variante | ETH3D Overall ↓ |
|---|---|
| Cross-attention | 1,061 |
| Solo global self-attention | 0,827 |
| **Alternating-Attention** | **0,709** |

### 3.3 Teste di predizione
- **Camera head**: prende i camera token, applica **4 layer di self-attention** più un layer lineare e produce `g_i`.
- **DPT head**: prende i token di patch da 4 blocchi intermedi (4, 11, 17, 23) e produce feature dense a piena risoluzione. Da queste, con convoluzioni 3×3, si ottengono:
  - la **depth** con la sua **incertezza aleatoria** `Σ^D`;
  - la **point map** con la sua incertezza `Σ^P`;
  - le **tracking features** `T_i`.
- **Tracking head**: un'architettura in stile **CoTracker2**.
  1. La feature di ogni query point viene campionata in modo bilineare dal frame della query.
  2. Viene correlata con le feature map di tutti i frame (piramide di correlazione).
  3. Layer di self-attention raffinano iterativamente posizioni, visibilità e confidenza.

---

## 4. Training

### 4.1 Loss
$$\mathcal{L} = \mathcal{L}_{camera} + \mathcal{L}_{depth} + \mathcal{L}_{pmap} + \lambda\,\mathcal{L}_{track}, \qquad \lambda = 0.05$$

- **Camera**: $\mathcal{L}_{camera} = \sum_i \|\hat g_i - g_i\|_\epsilon$, con la loss di Huber.
- **Depth**, pesata con l'incertezza aleatoria:

  $$\mathcal{L}_{depth} = \sum_i \|\Sigma^D_i \odot (\hat D_i - D_i)\| + \|\Sigma^D_i \odot (\nabla\hat D_i - \nabla D_i)\| - \alpha \log \Sigma^D_i$$

  Il primo termine è il residuo, il secondo è il residuo sui **gradienti spaziali** e il terzo impedisce la soluzione banale Σ → 0. Il valore di `α` non è indicato nel testo.
- **Point map**: stessa forma della depth, con `P` e `Σ^P`.
- **Tracking**:

  $$\mathcal{L}_{track} = \sum_j \sum_i \|y_{j,i} - \hat y_{j,i}\|$$

  È sommata sulle query `j` e sui frame `i`, più una **binary cross-entropy sulla visibilità**.

### 4.2 Normalizzazione del ground truth
- Il GT è espresso nel sistema della prima camera e **normalizzato con la distanza media dei punti dall'origine**.
- Le **predizioni NON vengono normalizzate**: la rete deve imparare da sola la normalizzazione.
- **Conseguenza:** le uscite di VGGT sono **a meno di un fattore di scala**, non metriche.

### 4.3 Dati e setup
- **Dati di training**: un mix di dataset reali e sintetici, tra cui Co3Dv2, BlendMVS, DL3DV, MegaDepth, **Kubric**, WildRGB, ScanNet, HyperSim, Mapillary, Habitat, Replica, MVS-Synth, **PointOdyssey**, Virtual KITTI, Aria Synthetic Environments e **Aria Digital Twin**, più asset sintetici.
  - **Nota:** ADT è anche una delle sorgenti di TAPVid-3D *(possibile sovrapposizione tra training e test, da tenere presente)*.
- **Ottimizzazione**:
  - AdamW, **160K iterazioni**, schedule coseno, LR di picco 2e-4, 8K step di warmup.
  - **2–24 frame per scena**, 48 frame per batch.
  - Lato lungo 518, lato corto tra 168 e 518 (multiplo di 14), aspect ratio 0,33–1,0; augmentation di colore.
  - Gradient clipping a 1,0, **bfloat16** e gradient checkpointing.
- **Calcolo**: **64 A100 per 9 giorni**.

### 4.4 Ablation sulle loss (ETH3D Overall ↓)
| Variante | Overall |
|---|---|
| Senza loss camera | 0,834 |
| Senza loss depth | 0,727 |
| **Senza loss di tracking** | **0,790** |
| Modello completo | **0,709** |

La loss di tracking **migliora anche la geometria 3D**: imparare le corrispondenze aiuta la ricostruzione.

---

## 5. Risultati

### 5.1 Posa della camera (AUC@30 ↑)
| Metodo | RealEstate10K | CO3Dv2 | Tempo |
|---|---|---|---|
| DUSt3R | 67,7 | 76,7 | |
| MASt3R | 76,4 | 81,8 | |
| VGGSfM v2 | 78,9 | 83,4 | |
| **VGGT (feed-forward)** | 85,3 | 88,2 | **~0,2 s** |
| **VGGT + BA** | **93,5** | **91,8** | ~1,8 s |

### 5.2 Depth multi-vista (DTU, Overall ↓)
- VGGT: **0,382** (Acc 0,389, Comp 0,374), **senza camere GT**.
- DUSt3R: 1,741.
- GeoMVSNet: 0,295, ma usa le camere note.

### 5.3 Point map (ETH3D, Acc / Comp / Overall ↓)
| Metodo | Acc | Comp | Overall |
|---|---|---|---|
| DUSt3R | 1,167 | 0,842 | 1,005 |
| MASt3R | 0,968 | 0,684 | 0,826 |
| VGGT (testa point map) | 0,901 | 0,518 | 0,709 |
| **VGGT (depth + camera)** | **0,873** | **0,482** | **0,677** |

### 5.4 Matching a due viste (ScanNet-1500, AUC@5/10/20 ↑)
VGGT ottiene **33,9 / 55,2 / 73,4**, sopra Roma (31,8 / 53,4 / 70,9) e DKM (29,4 / 50,7 / 68,3). Ci riesce **senza essere addestrato specificamente per il matching a due viste**.

### 5.5 Point tracking dinamico su TAP-Vid (il risultato più rilevante per il progetto)
**Importante:** questo risultato **non usa la tracking head di VGGT così com'è**. Gli autori prendono **CoTracker2**, **sostituiscono il suo backbone con le feature di VGGT** e fanno **fine-tuning su Kubric**.

| Metodo | Kinetics AJ / δ_avg^vis / OA | RGB-Stacking AJ / δ_avg^vis / OA | DAVIS AJ / δ_avg^vis / OA |
|---|---|---|---|
| CoTracker | 49,6 / 64,3 / 83,3 | 67,4 / 78,9 / 85,2 | 61,8 / 76,1 / 88,3 |
| **CoTracker + VGGT** | **57,2 / 69,0 / 88,9** | **72,1 / 84,0 / 91,6** | **64,7 / 77,5 / 91,4** |

Le feature di VGGT quindi **si trasferiscono bene alle scene dinamiche**, anche se VGGT è stato addestrato soprattutto su scene statiche.

### 5.6 Novel view synthesis (GSO, PSNR / SSIM / LPIPS)
- VGGT-NVS: 30,41 / 0,949 / 0,033, **senza camere in input**, con 4 viste e il 20% dei dati di LVSM.
- LVSM: 31,71 / 0,957 / 0,027.

### 5.7 Tempo e memoria (H100, FlashAttention-3, 336×518, solo backbone)
| #Frame | Tempo | Memoria GPU |
|---|---|---|
| 1 | 0,04 s | 1,88 GB |
| 10 | 0,14 s | 3,63 GB |
| 50 | 1,04 s | 11,41 GB |
| 200 | 8,75 s | 40,63 GB |

La DPT head aggiunge circa 0,03 s e 0,2 GB **per frame**. L'attenzione globale fa crescere la memoria con il numero totale di token.

---

## 6. Limiti dichiarati dagli autori

- Non supporta immagini **fisheye o panoramiche**.
- Le prestazioni calano con **rotazioni estreme** delle immagini in input.
- **Fallisce con deformazioni non rigide consistenti**, perché è stato addestrato soprattutto su scene statiche. Gli autori suggeriscono il **fine-tuning** per questi casi.
- La memoria cresce con il numero di frame, a causa dell'attenzione globale.

---

## 7. Codice ufficiale: uso pratico

### 7.1 Checkpoint e licenze
| Checkpoint | Licenza |
|---|---|
| `facebook/VGGT-1B` | CC-BY-NC 4.0 (**non commerciale**). Va bene per un progetto universitario |
| `facebook/VGGT-1B-Commercial` | Licenza con accesso controllato (gated) che permette l'uso commerciale (tranne quello militare) |

Il codice ha una licenza propria ("VGGT License v1", Meta). Le versioni 500M e 200M non sono state rilasciate.

### 7.2 Uso di base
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
    predictions = model(images)                                   # opzionale: query_points=...
extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
```
- **dtype su Colab**: una T4 ha compute capability 7.5, quindi usa **float16**. Una A100 o L4 (8.x) usa **bfloat16**.
- **Preprocessing** (`load_and_preprocess_images`):
  - `mode="crop"` (default): larghezza 518, altezza arrotondata a un multiplo di 14, e **crop centrale se l'immagine è più alta che larga**;
  - `mode="pad"`: 518×518 con padding bianco.
- Gli estrinseci seguono la convenzione **OpenCV camera-from-world** (mondo = prima camera).
- Per ottenere la nuvola di punti, il README consiglia `unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)` (depth + camera) invece della testa delle point map, perché è più accurato.

### 7.3 Output (`model(images, query_points)`)
| Chiave | Shape | Contenuto |
|---|---|---|
| `pose_enc` | `[B, S, 9]` | Codifica della camera (l'ultima iterazione; `pose_enc_list` le contiene tutte) |
| `depth`, `depth_conf` | `[B, S, H, W, 1]`, `[B, S, H, W]` | Profondità e confidenza |
| `world_points`, `world_points_conf` | `[B, S, H, W, 3]`, `[B, S, H, W]` | Point map (sistema della prima camera) e confidenza |
| `track` | `[B, S, N, 2]` | Tracce 2D (l'ultima iterazione di raffinamento) |
| `vis`, `conf` | `[B, S, N]` | Visibilità e confidenza (dopo la sigmoide) |

### 7.4 Tracking head: dettagli dal codice
- `TrackHead(..., iters=4, stride=2, corr_levels=7, corr_radius=4, hidden_size=384)`: esegue **4 iterazioni di raffinamento** e restituisce la lista delle predizioni di ogni iterazione.
- `query_points` hanno shape `[N, 2]` o `[B, N, 2]`, in **coordinate pixel `(x, y)` dell'immagine preprocessata** (il tensore largo 518), **non dell'immagine originale**. Anche le tracce in output sono in quel sistema di coordinate.
- **Il frame della query è sempre il frame 0.** `base_track_predictor.py` fissa nel codice `fmaps[:, 0]` e `coords[:, 0]`, e l'API non ha un argomento per scegliere un altro frame. Il paper dice che si potrebbe usare qualsiasi frame, ma il codice rilasciato non lo supporta.
- La testa rilasciata viene dal training di VGGT, fatto **soprattutto su scene statiche**. Il tracker dinamico CoTracker2 + VGGT della tabella in 5.5 **non è nel repo** (per quanto si è potuto verificare).

### 7.5 Demo e fine-tuning
- **Demo**:
  - `demo_gradio.py`;
  - `demo_viser.py --image_folder ...` per la visualizzazione 3D;
  - `demo_colmap.py --scene_dir ... [--use_ba]`, che esporta in formato COLMAP. Con il BA usa il tracker di VGGT, regolato da `--max_query_pts` (default 4096) e `--query_frame_num` (default 8).
- **Fine-tuning**: la cartella `training/` contiene una re-implementazione del codice di training, con un esempio su Co3D.
  - La configurazione di default **congela l'aggregator** e addestra solo le teste camera e depth.
  - Secondo il README di training, la tracking head "può migliorare leggermente l'accuratezza ma non è necessaria".
  - Per evitare errori di memoria (OOM) ci sono `max_img_per_gpu` e `accum_steps`.

---

## 8. Note pratiche per il progetto

- **Tracking 2D su TAP-Vid con VGGT** (Q3 del progetto):
  - Il **frame della query deve essere il frame 0**. Per la modalità *query first* di TAP-Vid significa riordinare la sequenza in modo che inizi dal frame della query. Per la modalità *strided*, dove le query vanno tracciate anche all'indietro nel tempo, un'opzione è eseguire VGGT due volte: sui frame da `t_q` in avanti e sulla sequenza invertita fino a `t_q` *(inferenza)*.
  - **Coordinate**: TAP-Vid lavora a 256×256, VGGT a 518 di larghezza (multiplo di 14). Le query vanno convertite nelle coordinate dell'immagine preprocessata, e le tracce riportate a 256×256 prima di calcolare le metriche. Con `mode="crop"` sulle immagini verticali, il crop centrale può **tagliare via dei query point**. Un resize diretto a una dimensione multipla di 14 (per esempio 518×518) evita il problema *(inferenza)*.
  - **Visibilità**: la testa restituisce `vis` e `conf`, entrambi in [0, 1]. Serve una soglia per ottenere il flag binario di TAP-Vid (per esempio `vis > 0.5`, oppure `vis * conf`). La scelta influisce su AJ e OA *(inferenza)*.
- **Memoria su Colab**: un video Kinetics da 250 frame supera quello che una T4 può gestire (200 frame richiedono già circa 40 GB su una H100). Soluzioni possibili: sottocampionare i frame, elaborare a blocchi temporali sovrapposti oppure usare risoluzioni più basse. I blocchi cambiano il frame di riferimento, quindi le tracce vanno ricucite tra loro *(inferenza)*.
- **Difetti attesi** (utili per la selezione del subset, Q1):
  - La tracking head rilasciata è stata addestrata soprattutto su **scene statiche**, quindi le **deformazioni non rigide forti** sono un punto debole evidente (gli autori lo dicono esplicitamente).
  - Sono problematiche anche le rotazioni estreme della camera e le sequenze molto lunghe.
- **Tracking 3D con VGGT** (Q7 del progetto): VGGT predice depth, camere e point map **nel sistema della prima camera e a meno di scala**. Per confrontarsi con TAPVid-3D bisogna portare i punti 3D nel **sistema camera di ogni frame** usando gli estrinseci di VGGT (`X_cam_t = R_t · X_world + t_t`). Lo scaling global median di TAPVid-3D compensa il fattore di scala *(inferenza)*.
- **Possibile sovrapposizione tra training e test**: VGGT è stato addestrato **anche su Aria Digital Twin e Kubric**. ADT è una delle sorgenti di TAPVid-3D, e Kubric è il dataset sintetico di training di TAP-Vid. Vale la pena citarlo nella relazione quando si commentano i risultati su ADT.

---

## 9. Punti poco chiari o incoerenti nelle fonti

1. **Frame della query**: il paper dice che qualsiasi frame può fare da frame di query, ma il codice rilasciato fissa il frame 0.
2. **Tempo con BA**: un passaggio del paper parla di "circa 22 secondi", mentre le Tab. 1 e 10 indicano circa 1,8 s.
3. **Parametri**: circa 1,2B nel paper, "1B" nel nome del checkpoint su Hugging Face.
4. **CO3Dv2**: il README riporta numeri più alti (89,98 / 90,37, da checkpoint o protocollo aggiornati) rispetto alla Tab. 1 del paper (88,2).
5. Il valore di `α` nel termine di incertezza della loss non è indicato nel testo.
6. Il tracker dinamico (CoTracker2 + VGGT, con fine-tuning su Kubric) non è tra il codice verificato.
