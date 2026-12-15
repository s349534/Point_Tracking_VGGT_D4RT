# D4RT: Efficiently Reconstructing Dynamic Scenes One D4RT at a Time

> **Paper:** C. Zhang, G. Le Moing, S. Koppula, I. Rocco, L. Momeni, J. Xie, S. Sun, R. Sukthankar, J. K. Barral, R. Hadsell, Z. Ghahramani, A. Zisserman, J. Zhang, M. S. M. Sajjadi (Google DeepMind, UCL, Oxford). arXiv: [2512.08924](https://arxiv.org/abs/2512.08924) (v2, 10 dicembre 2025). La traccia del progetto lo cita come CVPR 2026.
> **Codice:** il codice originale non è stato rilasciato. La traccia consiglia **OpenD4RT**, [Lijiaxin0111/Open-d4rt](https://github.com/Lijiaxin0111/Open-d4rt), una re-implementazione PyTorch **non ufficiale** che si dichiara "non affiliata né approvata dagli autori originali".
> **Fonti di queste note:** testo del paper (arXiv HTML v2), README di OpenD4RT e il suo codice: `src/model/{d4rt,encoder,query_embedding,decoder,heads}.py`, `infer_track_3d.py`, `src/eval/tasks.py`, `configs/model_effective.yaml`, più la pagina dei checkpoint su Hugging Face. Le parti dedotte e non scritte esplicitamente sono segnalate con *(inferenza)*.

---

## 1. L'idea in una frase

D4RT ricostruisce una **scena dinamica (4D)** da un **video monoculare** con **un unico encoder**, che riassume tutto il video in una rappresentazione della scena `F`. Poi un **decoder leggero** viene **interrogato in modo indipendente, punto per punto**. Ogni query chiede:

> "**Dove si trova**, al tempo `t_tgt`, il punto che ho visto nel pixel `(u, v)` del frame `t_src`, **espresso nel sistema di riferimento della camera al tempo `t_cam`**?"

Scegliendo opportunamente la query, la stessa interfaccia dà depth, nuvole di punti, posa e intrinseci della camera, e tracking 2D/3D dei punti (compreso il tracking denso di tutti i pixel). Poiché le query sono indipendenti, il metodo è **molto efficiente**: si decodificano solo le query che servono, e in parallelo.

---

## 2. Architettura

```
video (T frame, ridimensionati a 256×256 QUADRATI)  +  token dell'aspect ratio
   │  patchify 3D 2×16×16 (tempo × altezza × larghezza)
   ▼
encoder ViT (attenzione locale per frame alternata ad attenzione globale)  ──►  rappresentazione della scena F
                                                                                   │ (memoria)
query q = (u, v, t_src, t_tgt, t_cam)                                              │
   │  Fourier(u,v) + emb(t_src) + emb(t_tgt) + emb(t_cam) + patch RGB 9×9 attorno a (u,v) in t_src
   ▼                                                                               ▼
token della query ──► Decoder: 8 blocchi di CROSS-attention verso F (NESSUNA attenzione tra query)
                   │
                   ▼
   teste: punto 3D P ∈ ℝ³ (principale)  +  posizione 2D, visibilità, spostamento, normale, confidenza (ausiliarie)
```

### 2.1 Encoder
- Un **ViT** con **attenzione intercalata**: **locale** (dentro ogni frame) e **globale** (tra tutti i frame). È la stessa idea dell'Alternating-Attention di VGGT, ma applicata a token video.
- Il modello finale è un **ViT-g**: 40 layer, circa 1 miliardo di parametri, con **patch spazio-temporali 2×16×16** (2 frame × 16×16 pixel).
- Il video viene **ridimensionato a un quadrato** (256×256). L'**aspect ratio** originale viene passato come **token aggiuntivo**.
- L'**inizializzazione da VideoMAE (v2)** fa una grande differenza (vedi l'ablation nella sezione 6.4).
- L'output è la rappresentazione globale `F`, calcolata **una sola volta** per video.

### 2.2 La query e il suo embedding
Una query è `q = (u, v, t_src, t_tgt, t_cam)`:

| Componente | Significato |
|---|---|
| `(u, v) ∈ [0,1]²` | Coordinate pixel normalizzate del punto |
| `t_src` | Frame in cui il punto viene osservato |
| `t_tgt` | Istante in cui si vuole sapere **dove si trova il punto** |
| `t_cam` | Frame nel cui **sistema di coordinate della camera** si esprime la risposta |

Il token della query è la **somma** di quattro parti:
1. **Fourier features** di `(u, v)`. In OpenD4RT: 8 bande più l'input stesso, 34 dimensioni, seguite da un layer lineare.
2. Tre **embedding discreti appresi** per `t_src`, `t_tgt` e `t_cam`. In OpenD4RT sono tabelle `nn.Embedding(48, hidden)`, una per indice temporale.
3. Una **patch RGB locale 9×9** attorno a `(u, v)` nel frame `t_src`. In OpenD4RT viene estratta con `grid_sample` (243 dimensioni) e passata in un MLP. Secondo il paper questa patch dà un **grande guadagno**: le dimensioni di patch da 9 a 12 funzionano meglio, e senza di essa l'ATE su Sintel passa da 0,091 a 0,173.

La somma passa poi in una LayerNorm.

### 2.3 Decoder
- Ha **8 blocchi di sola cross-attention** verso `F`, con circa 144 milioni di parametri.
- **Le query non si vedono tra loro.** Il paper riporta che aggiungere self-attention tra le query causa **forti cali** di prestazioni. L'indipendenza è ciò che permette di decodificare un numero arbitrario di query, a blocchi, in parallelo.

### 2.4 Teste di output
- **Output principale**: `P = D(q, F) ∈ ℝ³`, la **posizione 3D** del punto (`u, v, t_src`) **al tempo `t_tgt`**, nel **sistema camera di `t_cam`**.
- **Teste ausiliarie** (aiutano il training): posizione 2D `uv`, **visibilità** (logit), **spostamento** (moto 3D), **normale** e **confidenza** `c`.

---

## 3. Come si ottiene ogni task scegliendo la query

| Task | Query | Procedura |
|---|---|---|
| **Depth** del frame `i` | `t_src = t_tgt = t_cam = i`, tutti i pixel | Si prende la componente `z` di `P` |
| **Nuvola di punti** in un sistema comune | Tutti i pixel di ogni frame, `t_tgt = t_src`, **`t_cam` fisso** | Tutti i punti finiscono nello stesso sistema camera |
| **Tracking 3D** | `(u, v, t_src)` fissi, `t_tgt` variabile | Con `t_cam = t_tgt` la traccia è nel sistema camera di ogni frame (come in TAPVid-3D). Con `t_cam` fisso è in un sistema comune (world tracking) |
| **Tracking 2D** | Come per il tracking 3D | Si usa la **testa 2D ausiliaria** (`uv`) oppure si proietta `P` con gli intrinseci *(il paper non lo descrive in modo esplicito)* |
| **Posa della camera** tra i frame `i` e `j` | Una griglia `(h × w)` di punti del frame `i`, decodificata due volte: `(u_k, v_k, i, i, i)` e `(u_k, v_k, i, i, j)` | Gli stessi punti 3D espressi in due sistemi camera, poi **Umeyama** (trasformazione rigida) |
| **Intrinseci** | Punti con `t_src = t_tgt = t_cam` | Con il punto principale in `(0.5, 0.5)`: `f_x = p_z (u − 0.5) / p_x` e `f_y = p_z (v − 0.5) / p_y`, poi la **mediana** sui punti |
| **Tracking denso** (tutti i pixel) | Algoritmo 1 con una **occupancy grid** | Evita di ri-tracciare i pixel già coperti da tracce esistenti, per uno speedup di 5–15× |

---

## 4. Training

### 4.1 Loss
La loss è mediata sulle `N` query:

$$\mathcal{L} = \lambda_{3D}\mathcal{L}_{3D} + \lambda_{2D}\mathcal{L}_{2D} + \lambda_{vis}\mathcal{L}_{vis} + \lambda_{disp}\mathcal{L}_{disp} + \lambda_{conf}\mathcal{L}_{conf} + \lambda_{normal}\mathcal{L}_{normal}$$

| Termine | Forma | Peso |
|---|---|---|
| Punto 3D | L1 sui punti **normalizzati**: normalizzati per la depth media, poi la trasformazione `sign(x)·log(1+|x|)` | 1,0 |
| Posizione 2D | ausiliaria | 0,1 |
| Visibilità | binary cross-entropy | 0,1 |
| Spostamento | ausiliaria | 0,1 |
| Confidenza | l'errore 3D pesato con `c`, più un termine `−log c` | 0,2 |
| Normale | coseno | 0,5 |

**Conseguenza della normalizzazione:** come VGGT, D4RT ragiona **a meno di un fattore di scala** *(inferenza dalla normalizzazione)*.

### 4.2 Setup
- **Ottimizzatore**: AdamW con weight decay 0,03; warmup di 2.500 step fino a LR 1e-4, poi decadimento coseno fino a 1e-6; gradient clipping a 10.
- **Clip**: **48 frame**, **256×256**, **2.048 query** per esempio.
- **Campionamento delle query**:
  - il 30% vicino ai bordi (trovati con un filtro di Sobel);
  - `t_tgt = t_cam` con probabilità 0,4.
- **Augmentation**: color jitter, eliminazione di frame (p = 0,2), sfocatura (p = 0,4), crop con scala 0,3–1,0, zoom (p = 0,05).
- **Dati**: BlendedMVS, Co3Dv2, Dynamic Replica, **Kubric**, MVS-Synth, **PointOdyssey**, ScanNet++, ScanNet, TartanAir, Virtual KITTI e **Waymo Open**.
  - **Nota:** Waymo Open è la sorgente di DriveTrack in TAPVid-3D, e Kubric è il dataset sintetico di TAP-Vid *(possibile sovrapposizione tra training e test, da citare)*.
- **Calcolo**: **500K step**, batch 1, **64 TPU**, poco più di 2 giorni. Le ablation usano 300K iterazioni con batch 16.

---

## 5. Efficienza

- L'encoder gira **una sola volta**. Dopo, il costo è proporzionale solo al **numero di query** che servono, e queste vengono decodificate in parallelo perché indipendenti.
- **Stima della posa**: oltre 200 FPS su una A100. Il paper dichiara che è "**9× più veloce di VGGT e 100× più veloce di MegaSaM**".
- **Tab. 3**: numero massimo di tracce su tutto il video che si possono calcolare mantenendo un certo FPS.

| Metodo | 60 FPS | 24 FPS | 10 FPS | 1 FPS |
|---|---|---|---|---|
| DELTA | 0 | 5 | 408 | 5.770 |
| SpatialTrackerV2 | 29 | 84 | 219 | 2.290 |
| **D4RT** | **550** | **1.570** | **3.890** | **40.180** |

Il testo parla di uno speedup di 18–300×, ma il "300×" non si ricava dalla tabella: 40.180 / 2.290 ≈ 17,5.

---

## 6. Risultati

### 6.1 Tracking 3D su TAPVid-3D (Tab. 4)
I valori sono in [0, 1], non in percentuale. Il paper riporta due configurazioni: **senza** e **con intrinseci GT**.

| Configurazione | DriveTrack AJ / APD / OA | ADT AJ / APD / OA | PStudio AJ / APD / OA |
|---|---|---|---|
| Coordinate camera, **senza** intrinseci GT | 0,257 / 0,345 / 0,875 | 0,240 / 0,319 / 0,926 | 0,138 / 0,186 / 0,897 |
| Coordinate camera, **con** intrinseci GT | 0,304 / 0,410 / 0,875 | 0,307 / 0,408 / 0,926 | 0,372 / 0,498 / 0,897 |

| Coordinate mondo | DriveTrack APD / L1 | ADT APD / L1 |
|---|---|---|
| Senza intrinseci GT | 0,373 / 0,020 | 0,319 / 0,096 |
| Con intrinseci GT | 0,470 / 0,017 | 0,398 / 0,093 |

D4RT **non è il migliore ovunque**:
- Senza intrinseci GT, **SpatialTrackerV2** è migliore su ADT: AJ 0,260 contro 0,240, APD 0,342 contro 0,319, e APD in coordinate mondo 0,336 contro 0,319.
- **CoTracker3 + VGGT** ha un OA più alto su ADT: 0,937 contro 0,926.

### 6.2 Depth e nuvole di punti (Tab. 5)
| Metodo | L1 nuvola di punti Sintel / ScanNet | AbsRel Sintel (S / SS) | ScanNet | KITTI | Bonn |
|---|---|---|---|---|---|
| π³ | 1,139 / 0,030 | 0,241 / 0,163 | 0,021 / 0,019 | 0,055 / 0,053 | **0,033 / 0,032** |
| **D4RT** | **0,768 / 0,028** | **0,171 / 0,148** | **0,020 / 0,018** | 0,055 / **0,051** | 0,036 / 0,036 |

La Tab. 5 del paper contiene anche MegaSaM, VGGT, MapAnything e SpatialTrackerV2. D4RT **non è il migliore su Bonn**.

### 6.3 Posa della camera (Tab. 6)
| | Sintel ATE / RPE-T / RPE-R | ScanNet ATE / RPE-T / RPE-R | Pose AUC |
|---|---|---|---|
| **D4RT** | 0,065 / 0,024 / 0,126 | 0,014 / 0,010 / 0,302 | **83,5** |

La Pose AUC degli altri metodi: π³ 78,7, SpatialTrackerV2 75,7, MegaSaM 71,0, **VGGT 70,2**, MapAnything 68,7. π³ è migliore su ScanNet RPE-R (0,291). Dal testo estratto non è chiaro a quale dataset si riferisca la colonna AUC (probabilmente RealEstate10K).

### 6.4 Ablation (Sintel: AbsRel S, AbsRel SS, ATE, RPE-T, RPE-R; più basso è meglio)
| Ablation | Valori |
|---|---|
| **Senza** patch RGB locale | 0,366 / 0,306 / 0,173 / 0,031 / 0,262 |
| **Con** patch RGB locale | 0,302 / 0,257 / **0,091** / 0,028 / 0,245 |
| Backbone ViT-B | 0,319 / 0,232 / 0,145 / 0,034 / 0,266 |
| Backbone ViT-L | 0,256 / 0,214 / 0,073 / 0,027 / 0,191 |
| Backbone ViT-H | 0,226 / 0,173 / 0,070 / 0,028 / 0,186 |
| Backbone ViT-g | **0,191 / 0,168** / 0,078 / **0,026 / 0,160** |
| **Nessuna** inizializzazione | 0,738 / 0,520 / 0,334 / 0,139 / 1,126 |
| Inizializzazione VideoMAE | 0,302 / 0,257 / 0,091 / 0,028 / 0,245 |

- Le **loss ausiliarie** (2D, normale, spostamento, visibilità, confidenza) hanno ciascuna un effetto misurabile. Secondo gli autori introducono un "leggero compromesso tra depth e posa della camera".
- **Video lunghi** (Appendice B): KITTI viene diviso in blocchi allineati con Umeyama Sim(3), senza loop closure. Il paper riporta un ATE migliore di VGGT e π³ sulla sequenza 00, ma non dà numeri.

### 6.5 Tracking 2D su TAP-Vid
Il paper **non riporta** risultati su TAP-Vid (AJ, <δ_avg, OA). Per il progetto, il **tracking 2D con D4RT va costruito e valutato da voi** (Q3 del progetto ed estensione 2).

---

## 7. Limiti

Il paper **non ha una sezione esplicita sui limiti**. Gli unici compromessi dichiarati sono:
- le loss ausiliarie introducono un leggero compromesso tra depth e posa della camera;
- sulle sequenze lunghe non c'è loop closure, quindi si testa solo la "precisione grezza".

Limiti che derivano dal design *(inferenza)*:
- risoluzione di input bassa (256×256 quadrata, con distorsione per i video non quadrati);
- lunghezza della clip fissa (48 frame, determinata dalla dimensione degli embedding temporali);
- scala non garantita come metrica.

---

## 8. OpenD4RT (la re-implementazione da usare nel progetto)

### 8.1 Cosa contiene
- È una re-implementazione PyTorch non ufficiale (utente GitHub Lijiaxin0111, SII / RHOS Team), con licenza **Apache-2.0**.
- I **checkpoint** sono su Hugging Face (`Lijiaxin0111/OpenD4RT`, cartella `checkpoints/`), in totale circa **27,9 GB**. Ogni cartella contiene `opend4rt.ckpt` e `model.yaml`.

| Checkpoint | Frame | Dati di training |
|---|---|---|
| `OpenD4RT_32CLIP_9Dataset_NoAUG` | 32 | 9 dataset misti |
| `OpenD4RT_48CLIP_9Mix_NoCropAUG` | 48 | 9 dataset misti |

- I **9 dataset** sono PointOdyssey, Dynamic Replica, Kubric, TartanAir, Virtual KITTI 2, ScanNet, BlendedMVS, CO3D e MVS-Synth. Rispetto al paper **mancano ScanNet++ e Waymo Open**.

### 8.2 Il modello nel codice (`src/model/`)
`D4RTModel` = `VideoPatchTransformerEncoder` + `QueryEmbedder` + `IndependentQueryDecoder` + `D4RTHeads`.

**Encoder**
- Patchify con Conv3d, kernel = stride `(2, 16, 16)`, ed embedding posizionali sinusoidali.
- ViT-g: dimensione nascosta 1408, **40 layer**, 16 teste. L'attenzione è locale nei blocchi pari e globale in quelli dispari.
- `max_tokens = 6144`, con pooling adattivo oltre questa soglia. A 48×256×256 i token sono esattamente 24·16·16 = 6144.
- Inizializzato da VideoMAE2 ViT-g.

**Query embedder**
- Fourier features (8 bande, 34 dimensioni);
- tre tabelle `nn.Embedding(48, hidden)` per `t_src`, `t_tgt` e `t_cam`;
- una patch RGB 9×9 (243 dimensioni) passata in un MLP;
- le parti vengono sommate, poi si applica una LayerNorm.

**Decoder**
- 8 blocchi di sola cross-attention, dimensione nascosta 1280, 16 teste.
- `memory_proj` proietta da 1408 a 1280.

**Teste**: tutte lineari. `xyz_3d` (3), `uv_2d` (2), `visibility` (1, logit), `displacement` (3), `normal` (3) e `confidence` (1). La testa di confidenza **non ha attivazione**.

### 8.3 Input e output
- **Input**: frame RGB uint8 `[T, H, W, 3]`. Chi chiama il modello li ridimensiona a **256×256 quadrati** e li divide per 255 (senza normalizzazione media/deviazione standard). L'aspect ratio viene passato come token separato.
- **Lunghezza della clip**: 48 frame. I video più lunghi vengono divisi in "anchor clip" che includono sempre il frame 0, oppure gestiti con una finestra scorrevole ricucita con Umeyama.
- **Query**: `u, v` normalizzati in [0, 1]; `t_src` e `t_tgt` come indici a partire da 0. Ogni traccia viene decodificata **due volte**:
  - con `t_cam = t_tgt`, che dà `tracks_xyz_local` nel sistema camera di ogni frame, **che è quello che serve per TAPVid-3D**;
  - con `t_cam = 0`, che dà `tracks_xyz_ref0` nel sistema camera del frame 0.
- **Altri output**:
  - `tracks_uv_norm`: la traccia 2D, letta **direttamente dalla testa `uv_2d`**;
  - `tracks_visibility`: `sigmoid(logit) > 0.5`;
  - i logit di visibilità e la confidenza.
- **Posa**: la configurazione usa Umeyama su una griglia 32×32 (`_umeyama_rigid` e `_umeyama_sim3` in `src/eval/tasks.py`).
- **Intrinseci**: `tasks.py` usa la mediana di `z·|u−cx| / |x|`, con il punto principale in pixel `cx = 0.5(W−1)`. È una formula leggermente diversa da quella del paper.
- **Esportazione della depth**: non trovata nei file letti.

### 8.4 Esecuzione, training e valutazione
- **Installazione**: `conda env create -f environment.yml`, oppure `pip install -r requirements.txt`. La demo con Viser richiede `ffmpeg`.
- **Non esiste un comando generico "video → tracce".** `infer_track_3d.py` è un modulo di funzioni di supporto (`_infer_tracks`, …). Il vero punto di ingresso è la valutazione su **WorldTrack**, il benchmark proprio del repo:
  ```
  python eval_track3d_in_worldtrack.py --model-config $EXP/model.yaml --ckpt-path $EXP/opend4rt.ckpt \
      --data-root data/worldtrack_release --subsets adt_mini,po_mini,pstudio_mini,ds_mini \
      --num-frames 64 --query-chunk-size 4096 --device cuda --save-per-sequence
  ```
- **Demo**: `run_build_worldtrack_demo.sh`, poi `vis/serve_demo_viser.py`.
- **Training**: `train.py` più uno script torchrun per 8 GPU, che richiede `VIDEOMAE2_CKPT`. La configurazione `train_effective.yaml` usa:
  - 30K step, LR 4e-6 → 4e-7;
  - una quota di query difficili (hard query) di 0,2;
  - inizializzazione dal checkpoint a 32 frame, con embedding temporali interpolati.

  Il paper, per confronto, fa 500K step su 64 TPU.
- **Risultati del repo** (WorldTrack, APD / EPE, coordinate mondo; **non** sono metriche TAPVid-3D):

| Checkpoint | adt_mini | po_mini | pstudio_mini | ds_mini |
|---|---|---|---|---|
| 32CLIP | 0,6993 / 0,2964 | 0,6603 / 0,3397 | 0,7863 / 0,1811 | 0,7266 / 0,2944 |
| 48CLIP (64 frame) | 0,7220 / 0,2758 | 0,6799 / 0,3178 | 0,7960 / 0,1753 | 0,7248 / 0,2959 |

- **Differenze rispetto al paper**:
  - dati diversi (niente ScanNet++ né Waymo);
  - training molto più breve;
  - augmentation di crop e colore disattivate nella configurazione a 48 frame;
  - testa di confidenza senza attivazione;
  - formula degli intrinseci diversa.

  Il repo **non pubblica** numeri su depth, posa, TAP-Vid o TAPVid-3D.

---

## 9. Note pratiche per il progetto

- **Tracking 3D su TAPVid-3D** (il task naturale di D4RT, Q9 e Q10 del progetto):
  - Usare `tracks_xyz_local` (`t_cam = t_tgt`), che rispetta la convenzione di TAPVid-3D: **sistema camera di ogni frame**.
  - Query: da `queries_xyt` = `(x, y, t)` in pixel si calcolano `u = x/W` e `v = y/H`, e si pone `t_src = t`.
  - Poi si valuta con le metriche ufficiali (scaling median).
  - Attenzione al **limite di 48 frame**: le clip ADT hanno 300 frame e quelle DriveTrack fino a 300, quindi le clip lunghe vanno divise in blocchi o sottocampionate *(inferenza)*.
- **Tracking 2D su TAP-Vid** (Q3 del progetto; estensione 2 della traccia):
  - **Opzione A**: leggere direttamente la testa `uv_2d`.
  - **Opzione B**: proiettare `tracks_xyz_local` con gli intrinseci stimati (o con quelli mediani di `tasks.py`).
  - Confrontare le due opzioni è già di per sé un esperimento interessante *(inferenza)*.
  - Per la visibilità si usa `sigmoid(vis) > 0.5`, oppure si regola la soglia.
  - TAP-Vid è già 256×256, che corrisponde all'input di D4RT. Ma Kinetics e RGB-Stacking hanno 250 frame, contro i 48 del modello.
  - D4RT accetta **qualsiasi `t_src`**, quindi, a differenza di VGGT, non richiede che la query sia nel frame 0.
- **Difetti attesi** (utili per la Q1):
  - la risoluzione di input bassa (256 quadrata), che penalizza la precisione sub-pixel;
  - la clip corta (32/48 frame), che sui video lunghi obbliga a dividere in blocchi e ricucire;
  - i checkpoint open sono addestrati meno di quelli del paper;
  - la testa 2D è solo ausiliaria (peso 0,1 nella loss).
- **Memoria su Colab** *(inferenza)*: l'encoder ViT-g (circa 1 miliardo di parametri) richiede molta VRAM anche in inferenza. Conviene usare fp16/bf16, e i 27,9 GB di checkpoint non entrano tutti nel disco di Colab. Scaricare solo la cartella che serve, per esempio quella a 48 frame.
- **Possibile sovrapposizione con i benchmark**: sia il paper sia OpenD4RT addestrano su Kubric. Il paper usa anche Waymo Open (sorgente di DriveTrack). Vale la pena citarlo nella relazione.

---

## 10. Punti poco chiari o incoerenti nelle fonti

1. **Backbone**: il modello finale è ViT-g, ma le ablation usano ViT-L come default. La riga ViT-L della Tab. 9 non coincide con le righe di default delle Tab. 7 e 8. Un passaggio del paper parla di "ViT-L backbone with 66 decoder layers", mentre ovunque altrove i layer sono 8.
2. **Numeri su Sintel**: ViT-g nella Tab. 9 (0,191 / 0,168) non coincide con D4RT nella Tab. 5 (0,171 / 0,148).
3. **Iterazioni**: 500K step nella Sezione 4, 300K iterazioni nelle ablation.
4. **Speedup**: "18–300×" nel testo, ma dalla Tab. 3 si ricava al massimo circa 17,5×.
5. **Scaling su TAPVid-3D**: la Tab. 4 del paper non dice chiaramente quale scaling usa. I suoi valori (AJ circa 0,24–0,37) sono molto più alti di quelli del paper TAPVid-3D con scaling median (il migliore è circa 0,09). Questo suggerisce un protocollo o uno scaling diverso: va verificato prima di confrontare i numeri *(inferenza)*.
6. **OpenD4RT**: la lista TODO del README non è aggiornata rispetto alla notizia che il codice di training è stato rilasciato. Il nome del checkpoint `NoAUG` non coincide con il README, che parla di "color aug".
7. **Non letti**: la pagina del progetto d4rt-paper.github.io, `docs/training.md` di OpenD4RT, le loss, i data loader ed `eval_track3d_in_worldtrack.py`.
