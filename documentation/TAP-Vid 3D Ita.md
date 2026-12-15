# TAPVid-3D: A Benchmark for Tracking Any Point in 3D

> **Paper:** S. Koppula\*, I. Rocco\*, Y. Yang, J. Heyward, J. Carreira, A. Zisserman, G. Brostow, C. Doersch (Google DeepMind, UCL, Oxford). *NeurIPS 2024, Datasets & Benchmarks track* (secondo il BibTeX del repo). arXiv: [2407.05921](https://arxiv.org/abs/2407.05921). Versione letta: HTML v2, del 27 agosto 2024.
> **Pagina del progetto:** [tapvid3d.github.io](https://tapvid3d.github.io/). Questo è il link indicato nella traccia del progetto.
> **Codice e dati:** [google-deepmind/tapnet/tapvid3d](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d).
> **Fonti di queste note:** pagina del progetto, testo del paper (arXiv HTML v2), README di `tapnet/tapvid3d` e codice ufficiale `evaluation/metrics.py` ed `evaluation/evaluate_model.py`. Le parti dedotte e non scritte esplicitamente sono segnalate con *(inferenza)*. Per il benchmark 2D vedi [TAP-Vid Ita.md](TAP-Vid%20Ita.md).

---

## 1. Il problema: Tracking Any Point in 3D (TAP-3D)

### Definizione formale
- **Input**: un video e un insieme di **query point** `q = (x_q, y_q, t_q)`. Ogni query è una posizione 2D in pixel in un frame di query `t_q`, e il punto si assume visibile in quel frame. Ogni clip ha anche gli **intrinseci** della camera `(fx, fy, cx, cy)`. I baseline li usano per riproiettare in 3D le tracce 2D, anche se il paper non li elenca formalmente come input del task.
- **Output**, per ogni query e per ogni frame `t`:
  1. una **posizione 3D** `(X, Y, Z)` **in metri, nel sistema di riferimento della camera al frame `t`**;
  2. un flag binario di **visibilità**.
- Poiché le coordinate sono nel sistema camera di ogni frame, **il moto della camera fa parte della traiettoria ground truth**. Un punto fermo nel mondo si muove comunque se la camera si muove.

### Differenze con task affini
| Task | Differenza rispetto a TAP-3D |
|---|---|
| TAP 2D (TAP-Vid) | TAP-3D aggiunge la **profondità metrica**. Se le profondità predette sono corrette, le metriche 3D si riducono a quelle 2D |
| Scene flow | Lo scene flow è **istantaneo e denso** (tra due frame). TAP-3D è **a lungo raggio** (decine o centinaia di frame), **sparso** (solo i query point) e **gestisce le occlusioni** |
| Ricostruzione 3D / depth monoculare | TAP-3D è un task di tracking per punto, che non richiede una ricostruzione densa per video né un prior di forma 3D |
| Pose / object tracking 3D | Non serve un modello 3D noto né un'articolazione |

Nella Tab. 1 del paper TAP-3D è l'unico task con tutte e sei le proprietà: continuità a lungo termine, 3D, occlusione a livello di pixel, moto a livello di pixel, superfici non rigide e nessun modello 3D a priori.

---

## 2. Le tre sorgenti di dati

| Sorgente | #Clip (minival) | Traiettorie/clip | Frame/clip | #Video | #Scene | Risoluzione | fps |
|---|---|---|---|---|---|---|---|
| **Aria Digital Twin (ADT)** | 1.956 (50) | 1.024 | 300 | 215 | 22 | 512×512 | 30 |
| **DriveTrack (Waymo Open)** | 2.457 (50) | 256 | 25–300 | 2.457 | 252 | 1920×1280 | 10 |
| **Panoptic Studio (PStudio)** | 156 (50) | 50 | 150 | 156 | 1 | 640×360 | 30 |
| **Totale TAPVid-3D** | **4.569 (150)** | 50–1.024 | 25–300 | 2.828 | 255 | Multiple | 10/30 |

- L'abstract e il sito parlano di "4.000+ video reali". In realtà sono **4.569 clip** ricavate da 2.828 video sorgente.
- Il dato di "**2,1 milioni** di traiettorie 3D metriche" compare solo sul sito, non nel testo del paper.
- **Split**:
  - **minival**: 50 clip per sorgente, 150 in totale. È leggero e pensato per valutazioni rapide.
  - **full_eval**: tutte le clip rimanenti. Il paper a volte lo chiama "full_test".
- Il benchmark è **solo per la valutazione, non per il training**.

### 2.1 Aria Digital Twin (ADT): indoor, egocentrico
- **Sorgente**: riprese reali con occhiali Aria, in studi che riproducono ambienti domestici. Un **gemello digitale** (modelli 3D) di ogni studio fornisce lo pseudo-ground truth: maschere di segmentazione, pose 3D degli oggetti, depth map e pose della camera (estrinseci).
- **Generazione delle traiettorie**:
  1. Il pixel della query viene riproiettato in 3D usando la sua profondità: `Q_cam = K⁻¹ (x_q, y_q, 1)ᵀ · D_tq(x_q, y_q)`.
  2. La maschera di segmentazione dà l'ID dell'oggetto a cui appartiene il punto.
  3. Il punto viene portato nel sistema locale dell'oggetto, poi propagato a ogni frame con la posa dell'oggetto e quella della camera:

     $$(Q_{cam})_t = (P^{w}_{cam})_t \, (P^{obj}_{w})_t \, Q_{obj}$$

     Il punto resta quindi rigidamente solidale al suo oggetto.
- **Visibilità**: si confronta la profondità del punto proiettato con la depth map e si escludono le mani:

  $$v_t = \mathbb{1}\big[\, |Z((Q_{cam})_t) - D_t(u,v)| < \delta \,\big] \cdot (1 - H_t(u,v))$$

  Qui `H_t` è una maschera delle mani prodotta da un modello di segmentazione pre-addestrato, perché le mani non sono nel gemello digitale. Il paper non dà il valore di `δ`.

### 2.2 DriveTrack (Waymo Open): guida
- **Sorgente**: video di Waymo Open, con la pipeline di DriveTrack. Ogni frame ha una nuvola di punti **LiDAR** sincronizzata.
- **Generazione delle traiettorie**:
  - In un istante di campionamento si selezionano i punti LiDAR dentro la **bounding box 3D annotata a mano** di un veicolo scelto a caso.
  - Questi punti vengono propagati su tutto il video assumendo che il veicolo sia **rigido** e seguendo la posa della box, poi trasformati nel sistema camera.
- **Visibilità**: si ottiene una depth map densa interpolando il LiDAR sparso. Un punto è marcato **non visibile** se la sua profondità supera quella della mappa di oltre il **5% (relativo)**.
- **Query**: `t_q` è campionato uniformemente tra i frame in cui il punto è visibile, e `(x_q, y_q)` è la proiezione del punto 3D.
- Registrato su strade pubbliche di 6 città USA.

### 2.3 Panoptic Studio (PStudio): persone in una cupola multi-camera
- **Sorgente**: una cupola di **camere statiche** con attori che compiono azioni.
- **Generazione delle traiettorie**: dalle ricostruzioni pre-addestrate **Dynamic 3D Gaussians** (Luiten et al.). Si stima un 3D Gaussian Splatting rigido sul primo frame usando più viste, e i frame successivi vengono modellati con un moto as-rigid-as-possible.
  - Dalle gaussiane si renderizza una depth map pseudo-GT e si riproietta la query in 3D.
  - Si cerca la **gaussiana più vicina** al tempo `t_q`:

    $$i^* = \arg\min_i \big\| (Q_{cam})_{t_q} - (P^{w}_{cam})_{t_q} (\mu_i)_{t_q} \big\|$$

  - La traccia 3D è la traiettoria del centro di quella gaussiana, e la query 2D viene riproiettata a partire da essa.
- **Visibilità**: lo stesso confronto di profondità di ADT, senza il termine delle mani.
- Si tracciano solo i **personaggi deformabili in primo piano**. Lo sfondo è banale perché le camere sono ferme.
- I file npz **non contengono estrinseci** (camera statica).

### 2.4 Pulizia e validazione
- **Visibilità instabile**: le query vengono sovracampionate e si scartano le tracce la cui visibilità cambia stato più del 10% del numero di frame.
- **Tracce fuori dall'oggetto**: si rimuovono, tramite maschere di instance segmentation, le tracce che escono dall'oggetto mentre sono visibili. Per DriveTrack si usa SAM con come prompt la mediana geometrica delle traiettorie, il che elimina circa il 2–3% delle tracce iniziali.
- **PStudio**: si tengono solo le tracce che stanno sulle maschere del primo piano almeno il 75% del tempo, tra i diversi punti di vista.
- **Tracce statiche**: una traccia è statica se tutte le sue posizioni distano meno di 1 cm tra loro. Circa 10 video DriveTrack ne contengono, di solito auto ferme.
- Un campione dei video è stato inoltre controllato a mano.

---

## 3. Protocollo di valutazione

### Coordinate e risoluzione
- Le metriche sono calcolate **in metri, nel sistema di riferimento camera del GT**, frame per frame.
- Le soglie in pixel vengono convertite in metri usando intrinseci riscalati alla risoluzione di valutazione:
  - il **paper** dice "256×256 fissi, come in TAP-Vid";
  - il **codice** (`evaluate_model.py`) invece moltiplica tutti gli intrinseci per `s = 256 / min(H, W)`, quindi **il lato corto diventa 256 e l'aspect ratio si conserva**.

### Frame valutati
Nel codice ufficiale si valutano **tutti i frame** di ogni traccia, compresi quelli **precedenti** alla query e il **frame della query stesso**. È una differenza rispetto a TAP-Vid, dove il frame della query è sempre escluso. La query serve solo a scegliere il frame su cui calcolare il fattore di scala (sezioni 3.1 e 4).

### 3.1 Ambiguità di scala: le tre modalità di scaling
Un metodo monoculare può stimare il 3D solo **a meno di un fattore di scala**. Prima di calcolare le metriche, quindi, le predizioni vengono riscalate:

| Modalità | Definizione nel paper | Codice ufficiale | Cosa deve azzeccare il metodo |
|---|---|---|---|
| **Global median** (**metrica principale**, Tab. 3) | Un unico fattore per tutto il video: mediana dei rapporti `‖P‖ / ‖P̂‖` | `nanmedian(‖P_gt‖) / nanmedian(‖P̂‖)`, cioè un **rapporto di mediane** delle norme 3D, sui punti visibili sia nel GT sia nella predizione | **Tutta la scena** a meno di un'unica scala, coerente nello spazio e nel tempo |
| **Per-trajectory** | Un fattore per traccia: `‖P_tq‖ / ‖P̂_tq‖` al frame della query | `Z_gt(t_q) / Ẑ(t_q)`, usando la **componente z** e non la norma | Solo la **profondità relativa** di ogni punto rispetto al suo frame di query |
| **Local neighbourhood** | Per ogni traccia `i`, un "tubelet" di tutte le tracce GT `j` con `‖P^j_t − P^i_t‖ < τ` nello stesso frame, riscalato con il fattore della traccia `i` e valutato come un unico blocco. `τ` = 3 cm (ADT, PStudio), 10 cm (DriveTrack) | Default `local_neighborhood_thresh = 0.05` (**5 cm per tutte le sorgenti**). `evaluate_model.py` non lo modifica | La coerenza geometrica **locale** tra punti vicini |

Più lo scaling è permissivo, più l'AJ sale: **per-trajectory ≥ local neighbourhood ≥ global median**.

Il codice contiene anche modalità non descritte nel paper: `mean`, `none`, `reproduce_2d` e `median_on_queries`.

### Aggregazione
1. Le metriche si calcolano **per video**, sommando su tutte le tracce e tutti i frame.
2. Si fa la media sui video di ogni sorgente.
3. La colonna "Average" è la **media delle tre sorgenti con peso uguale**, non la media su tutti i video.

**Attenzione:** in `evaluate_model.py`, se il file di predizione manca o il calcolo delle metriche fallisce, il video riceve **0 su tutte le metriche** ed è comunque contato nella media. Gli errori quindi abbassano le medie in silenzio.

---

## 4. Metriche

**Notazione**, per la traccia `i` e il frame `t`:
- `P` = posizione 3D GT, `P̂` = posizione 3D predetta (e riscalata);
- `v` = visibile nel GT, `v̂` = predetto visibile.

### 4.1 Soglia adattiva alla profondità
Le soglie in pixel del 2D vengono "riproiettate" in metri usando la profondità GT del punto:

$$\delta_{3D}(P) = Z(P) \cdot \frac{\delta_{2D}}{f}, \qquad \delta_{2D} \in \{1, 2, 4, 8, 16\}\ \text{px}, \qquad f = \sqrt{f_x f_y}$$

- `Z` è la profondità **GT** (coordinata z nel sistema camera), non quella predetta.
- `f` è la focale media, calcolata dagli intrinseci riscalati alla risoluzione di valutazione.
- **Conseguenza:** la tolleranza **cresce linearmente con la profondità**. Un errore di 10 cm è grave su un punto vicino e accettabile su uno lontano. È coerente con l'incertezza della profondità monoculare.

Il confronto è stretto (`<`). Esiste una versione alternativa con **soglie metriche fisse**: 1 cm, 4 cm, 16 cm, 64 cm e 2,56 m (mappa nel codice `{1: 0.01, 2: 0.04, 4: 0.16, 8: 0.64, 16: 2.56}`).

### 4.2 APD: Average Percent of points within δ (3D)
La versione 3D del `<δ_avg` di TAP-Vid. Si calcola **solo sui punti visibili nel GT** e **ignora** la visibilità predetta:

$$\text{APD}_{\delta} = \frac{1}{V}\sum_{i,t} v^i_t \cdot \mathbb{1}\big[\, \|\hat P^i_t - P^i_t\| < \delta_{3D}(P^i_t) \,\big], \qquad V = \sum_{i,t} v^i_t$$

L'APD riportato è la **media sulle 5 soglie** (`average_pts_within_thresh`). Con profondità perfetta, APD_3D coincide con APD_2D.

### 4.3 OA: Occlusion Accuracy
Frazione di coppie (traccia, frame) in cui la visibilità predetta coincide con quella GT: la media di `1[v̂ = v]`. È identica all'OA di TAP-Vid.

### 4.4 3D-AJ: 3D Average Jaccard (metrica principale)
Con `α = 1[ ‖P̂ − P‖ < δ_3D(P) ]`:

$$\text{AJ}_\delta = \frac{\sum_{i,t} v\,\hat v\,\alpha}{\sum_{i,t} v \;+\; \sum_{i,t} (1-v)\,\hat v \;+\; \sum_{i,t} v\,\hat v\,(1-\alpha)}
\qquad
\text{3D-AJ} = \frac{1}{5}\sum_{\delta} \text{AJ}_\delta$$

- **TP** (numeratore): visibile nel GT, predetto visibile ed entro soglia.
- **Denominatore**: positivi GT (= TP + FN), più i punti predetti visibili ma occlusi nel GT, più i punti predetti visibili ma oltre soglia.

La struttura è la stessa dell'AJ 2D. Un punto visibile, predetto visibile ma troppo lontano, conta sia come FN sia come FP. Con profondità perfetta, il 3D-AJ si riduce al 2D-AJ.

Funzione ufficiale:
```
compute_tapvid3d_metrics(gt_occluded, gt_tracks, pred_occluded, pred_tracks,
                         intrinsics_params, get_trackwise_metrics=False,
                         scaling='median', query_points=None,
                         use_fixed_metric_threshold=False,
                         local_neighborhood_thresh=0.05, order='n t')
```
Chiavi restituite: `occlusion_accuracy`, `pts_within_{1,2,4,8,16}`, `jaccard_{1,2,4,8,16}`, `average_pts_within_thresh` (= **APD**) e `average_jaccard` (= **3D-AJ**).

---

## 5. Baseline

I baseline si dividono in tre famiglie:

1. **Tracker 2D + depth monoculare**: TAPIR, BootsTAPIR e CoTracker, portati in 3D con **ZoeDepth**. Il punto 2D viene riproiettato con gli intrinseci e la profondità predetta da ZoeDepth.
2. **Tracker 2D + SfM**: gli stessi tracker, con le tracce 2D importate in **COLMAP**. COLMAP esegue il mapping incrementale e i punti vengono convertiti in coordinate camera con gli estrinseci predetti.
3. **Metodi nativamente 3D**:
   - **SpatialTracker**, che usa ZoeDepth internamente.
   - **TAPIR-3D**, la variante degli autori addestrata solo su Kubric con GT 3D. Predice la log-depth di ogni punto rispetto al query point, con una loss L1.
   - **Static**: riproietta la query con la profondità GT e tiene il punto fermo nel sistema camera. È un lower bound, e usa comunque la profondità GT alla query.

---

## 6. Risultati

### Tab. 3: scaling global median (metrica principale)
3D-AJ per sorgente, più APD e OA medi. Le righe con \* sono su minival, le altre su full_eval.

| Metodo | 3D-AJ ADT | 3D-AJ DriveTrack | 3D-AJ PStudio | **3D-AJ Media** | APD Media | OA Media |
|---|---|---|---|---|---|---|
| Static | 4,9 | 3,9 | 5,9 | 4,9 | 9,4 | 70,7 |
| TAPIR + COLMAP | 7,1 | 8,9 | 6,1 | 7,4 | 12,4 | 76,1 |
| CoTracker + COLMAP | 8,0 | 11,7 | 8,1 | **9,3** | 15,0 | 79,1 |
| BootsTAPIR + COLMAP | 9,1 | **11,8** | 6,9 | **9,3** | 14,9 | 81,4 |
| TAPIR + ZoeDepth | 9,0 | 5,2 | 10,7 | 8,3 | 13,8 | 80,0 |
| CoTracker + ZoeDepth | **10,0** | 5,0 | 11,2 | 8,7 | 14,8 | 83,4 |
| BootsTAPIR + ZoeDepth | 9,9 | 5,4 | **11,3** | 8,8 | 14,8 | **84,8** |
| TAPIR-3D | 2,5 | 3,2 | 3,6 | 3,1 | 5,9 | 82,8 |
| SpatialTracker | 9,9 | 6,2 | 10,9 | 9,0 | **15,5** | 83,7 |
| BootsTAPIR + COLMAP\* | 7,3 | 9,3 | 6,2 | 7,6 | 12,4 | 79,5 |
| BootsTAPIR + ZoeDepth\* | 8,6 | 5,1 | 10,2 | 8,0 | 13,6 | 84,1 |
| SpatialTracker\* | 9,2 | 5,8 | 9,8 | 8,3 | 14,3 | 83,4 |

### Confronto con il 2D (Tab. 4: gli stessi tracker sul GT proiettato in 2D)
| Tracker | 2D-AJ ADT | 2D-AJ DriveTrack | 2D-AJ PStudio | 2D-AJ Totale | APD | OA |
|---|---|---|---|---|---|---|
| TAPIR | 48,6 | 57,2 | 48,7 | 53,2 | 67,4 | 80,5 |
| CoTracker | 54,2 | 59,8 | 51,0 | 57,2 | 74,2 | 84,5 |
| BootsTAPIR | 54,7 | 62,9 | 52,4 | 59,1 | 74,7 | 85,6 |

### Altri scaling (3D-AJ Media / APD Media / OA Media)
| Metodo | Per-trajectory (Tab. 5) | Local neighbourhood (Tab. 6) | Soglie metriche fisse, median (Tab. 7) |
|---|---|---|---|
| Static | 5,5 / 11,0 / 70,7 | 5,5 / 10,9 / 70,8 | 19,6 / 32,1 / 70,7 |
| TAPIR + COLMAP | 18,4 / 27,3 / 76,1 | 15,5 / 23,7 / 76,1 | 21,6 / 31,9 / 76,1 |
| CoTracker + COLMAP | 19,1 / 28,9 / 79,1 | 17,0 / 26,1 / 79,2 | 24,4 / 34,4 / 79,1 |
| BootsTAPIR + COLMAP | **20,6** / 30,4 / 81,4 | **17,8** / 27,0 / 81,5 | 24,7 / 34,7 / 81,4 |
| TAPIR + ZoeDepth | 11,9 / 18,8 / 80,0 | 11,0 / 17,6 / 80,1 | 26,1 / 37,6 / 80,0 |
| CoTracker + ZoeDepth | 12,0 / 19,8 / 83,4 | 11,4 / 18,8 / 83,5 | 27,8 / 38,8 / 83,4 |
| BootsTAPIR + ZoeDepth | 12,3 / 20,0 / 84,8 | 11,6 / 18,9 / 84,9 | 28,3 / 39,2 / 84,8 |
| TAPIR-3D | 8,6 / 15,0 / 82,8 | 6,1 / 11,0 / 82,8 | 17,0 / 25,6 / 82,8 |
| SpatialTracker | 13,6 / 22,5 / 83,7 | 12,0 / 19,9 / 83,8 | **28,5** / 40,2 / 83,7 |

### Conclusioni degli autori
- **Il tracking 3D è molto più difficile del 2D**: il 2D-AJ è 53–59, mentre il miglior 3D-AJ è circa 9 con lo scaling median. I principali modi di fallimento sono profondità rumorosa, **deriva della scala nel tempo** e **scala incoerente nello spazio**.
- **Dipende dalla sorgente**:
  - ZoeDepth va meglio su PStudio, dove quasi tutto si muove.
  - COLMAP va meglio su DriveTrack, dove la camera si muove molto. COLMAP però "fallisce completamente" nel ricostruire il contenuto in movimento.
- **La modalità di scaling cambia la classifica**: BootsTAPIR + COLMAP è primo con gli scaling per-trajectory e local, ma è a pari merito con lo scaling median.
- **TAPIR-3D** va male con gli scaling global e local, ma è competitivo su DriveTrack con lo scaling per-trajectory.
- Il baseline **Static** (4,9) è molto sotto gli altri, il che mostra che tracciare il moto conta davvero.
- Gli autori suggeriscono di **combinare** i punti di forza delle tre famiglie: tracking 2D, depth monoculare e geometria SfM.

---

## 7. Limiti dichiarati

- Le tre sorgenti non coprono tutti i domini: scene indoor da laboratorio, strade USA e un unico studio.
- Le annotazioni sono automatiche e possono contenere rumore dei sensori, nonostante i filtri.
- Si valutano solo oggetti **solidi e opachi**.
- ADT e PStudio sono ambienti di laboratorio con partecipanti consenzienti, e DriveTrack copre 6 città USA, quindi possono esserci bias.
- Il dataset **non è pensato per il training**.

---

## 8. Note pratiche per il progetto (dal README e dal codice ufficiale)

- **Installazione**:
  - solo metriche: `pip install "git+https://github.com/google-deepmind/tapnet.git"[tapvid3d_eval]`;
  - anche generazione dei dati: aggiungere `tapvid3d_generation`.
- **Generazione dei dati**: non c'è un download diretto. I file npz vanno **generati** in locale con `generate_adt`, `generate_pstudio` e `generate_drivetrack` (vedi `generate_all.sh`). Usare `--split=minival` per il solo minival.
  - ADT richiede di accettare i termini Aria e di usare `aria_dataset_downloader`.
  - Ogni sorgente ha la propria licenza (Waymo Open, Aria, Panoptic).
  - L'output è di circa 4.500 file npz in `tapvid3d_dataset/{adt,pstudio,drivetrack}`.
- **Formato npz**. Il codice legge queste chiavi; il README ne scrive alcune in modo diverso, quindi conviene fidarsi del codice:

  | Chiave | Shape | Contenuto |
  |---|---|---|
  | `images_jpeg_bytes` | `[T]` bytes JPEG | Frame da decodificare |
  | `tracks_XYZ` | `[T, N, 3]` | Posizioni 3D in **metri**, sistema camera (il README scrive `tracks_xyz`) |
  | `visibility` | `[T, N]` | Flag di visibilità |
  | `queries_xyt` | `[N, 3]` | Query come **`(x, y, t)`** (attenzione: in TAP-Vid è `[t, y, x]`) |
  | `fx_fy_cx_cy` | `[4]` | Intrinseci (il README li chiama `intrinsics`) |
  | `extrinsics_w2c` | `[T, 4, 4]` | Mondo→camera; solo ADT e DriveTrack |

  Nota che qui l'ordine è `[T, N, ...]` (prima il tempo), mentre in TAP-Vid è `[N, T, ...]`.
- **Le predizioni** per `evaluate_model.py` vanno in un npz per video, con lo stesso nome del file GT, contenente `tracks_XYZ` e `visibility`. I flag sono:
  - `--tapvid3d_dir` e `--tapvid3d_predictions`: cartelle del GT e delle predizioni;
  - `--use_minival` (default True);
  - `--depth_scalings` (default `median`);
  - `--data_sources_to_evaluate`.
- **Per la Q10 del progetto**: riportare 3D-AJ, APD e OA con scaling **median**, che è la metrica principale del paper, e dichiarare lo scaling usato.
- **Pose della camera**: la traccia avverte che i baseline basati su tracking 2D + depth richiedono un sistema di riferimento coerente. Il GT del benchmark è nel **sistema camera di ogni frame**. Un tracker + depth riproiettato frame per frame è già in quel sistema. Ma qualsiasi metodo che ragiona in coordinate mondo va riportato nel sistema camera con le pose: quelle di VGGT, oppure gli `extrinsics_w2c` del GT se se ne dichiara l'uso. Un esempio è un modello a velocità costante in 3D, dove conviene prima rimuovere il moto della camera *(inferenza)*.
- **Scala**: VGGT e Depth Anything 3 producono una geometria a meno di un fattore di scala (o con una scala metrica stimata). Lo scaling median compensa un unico fattore globale, ma non la deriva della scala tra i frame. È uno dei modi di fallimento evidenziati dagli autori.

---

## 9. Punti poco chiari o incoerenti nelle fonti

1. **Conteggi**: "4.000+ video" nell'abstract, ma la Tab. 2 riporta 4.569 clip da 2.828 video. Le scene per sorgente (22 + 252 + 1 = 275) non tornano con il totale di 255.
2. Il dato dei "**2,1M** di traiettorie" è solo sul sito.
3. **Nome dello split**: "full_test" in una sezione del paper, "full_eval" nelle tabelle e nel codice.
4. **Formato dei file**: l'appendice del paper parla di `.npy` con `tracks_xyz` / `query_xyt` / `camera_intrinsics`. Il README parla di `.npz` con `tracks_xyz` / `queries_xyt` / `intrinsics`. Il codice legge `tracks_XYZ`, `queries_xyt`, `fx_fy_cx_cy`.
5. **Scaling median**: il paper dice "mediana dei rapporti", il codice calcola un "rapporto delle mediane" delle norme.
6. **Scaling per-trajectory e local**: il paper usa la norma `‖P‖`, il codice usa la componente `z`.
7. **τ locale**: 3 / 10 cm nel paper, un default fisso di 5 cm nel codice.
8. **Risoluzione**: "256×256 fissi" nel paper; il codice porta il lato corto a 256 e conserva l'aspect ratio.
9. **Frame valutati**: il codice valuta tutti i frame, compresi quelli prima della query e il frame della query stesso; il paper non ne parla.
10. I video con predizioni mancanti contano come 0 nella media.
11. La formula dell'APD nel paper è per una singola soglia. Il valore riportato è la media sulle 5 soglie.
12. Il README cita `./run_all.sh`, ma nel repo c'è `generate_all.sh`.
13. Il testo non riporta il valore di `δ` nel test di visibilità di ADT né la procedura di campionamento delle query per ADT e PStudio.
14. La dimensione del dataset in GB non è indicata.
