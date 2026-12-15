# TAP-Vid: A Benchmark for Tracking Any Point in a Video

> **Paper:** C. Doersch, A. Gupta, L. Markeeva, A. Recasens, L. Smaira, Y. Aytar, J. Carreira, A. Zisserman, Y. Yang (DeepMind, VGG Oxford). *NeurIPS 2022, Datasets & Benchmarks track.* arXiv: [2211.03726](https://arxiv.org/abs/2211.03726). Versione letta: v2, del 31 marzo 2023.
> **Codice e dati:** [google-deepmind/tapnet](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md). Questo è il link indicato nella traccia del progetto.
> **Fonti di queste note:** testo del paper (arXiv HTML v2), README di `tapnet/tapvid` e codice ufficiale di valutazione `tapnet/tapvid/evaluation_datasets.py`. Le parti dedotte e non scritte esplicitamente sono segnalate con *(inferenza)*.

---

## 1. Il problema: Tracking Any Point (TAP)

### Definizione formale
- **Input**: un video e un insieme di **query point** `(x, y, t)`. Ogni query è una posizione 2D in un frame di riferimento `t`.
- **Output** per ogni query e per ogni frame `t'` del video:
  1. una posizione `(x_t', y_t')`, cioè dove si trova ora quel punto fisico;
  2. un flag binario di **occlusione** `o_t'`, cioè se il punto è visibile o no.
- Quando il punto è occluso, la posizione predetta è considerata *priva di significato* e non viene valutata.
- Il punto va seguito **sulla stessa superficie fisica** per tutto il video (clip di circa 10 s). Il metodo è **class-agnostic** e deve funzionare anche su oggetti deformabili e poco testurizzati.

### Restrizione di scope
Il punto e la superficie devono essere identificabili **senza ambiguità a partire da un singolo pixel**. Per questo sono **esclusi liquidi, gas e oggetti trasparenti**.
Non serve annotare tutti i punti: per valutare basta un **campione sufficientemente casuale** dei punti tracciabili.

### Differenze con task affini

| Task | Limite rispetto a TAP |
|---|---|
| Box / segment tracking | Informazione limitata su deformazioni e rotazioni |
| Optical flow | Lavora solo su **coppie di frame** e stima poco l'occlusione. TAP è "optical flow su lunghi orizzonti temporali con stima dell'occlusione" |
| Keypoint matching (SfM) | Matching sparso, in difficoltà su oggetti deformabili o poco testurizzati, per lo più su scene statiche |
| Semantic keypoint tracking (volti, mani, pose) | Keypoint scelti a mano per ogni categoria, quindi non class-agnostic |
| PIPs (lavoro concorrente) | Valutato principalmente su BADJA, che ha solo 9 video |

---

## 2. I quattro dataset

| Dataset | #Video | Punti medi/video | #Frame | Risoluzione originale | Tipo | Risoluzione di valutazione |
|---|---|---|---|---|---|---|
| **TAP-Vid-Kinetics** | 1.189 | 26,3 | 250 | ≥ 720p | Reale | 256×256 |
| **TAP-Vid-DAVIS** | 30 | 21,7 | 34–104 | 1080p | Reale | 256×256 |
| **TAP-Vid-Kubric** | 38.325 train / 799 val | flessibile | 24 | 256×256 | Sintetico | 256×256 |
| **TAP-Vid-RGB-Stacking** | 50 | 30 | 250 | 256×256 | Sintetico | 256×256 |

In totale sono stati annotati a mano **31.951 punti** (31.301 + 650) su **1.219 video reali** (1.189 + 30).

### TAP-Vid-Kinetics (reale)
- Video presi dal **validation set di Kinetics-700**, scegliendo a caso tra quelli disponibili almeno a 720p, perché una risoluzione più alta aiuta l'annotazione.
- Clip YouTube "in the wild": più oggetti in movimento, camera mobile, illuminazione non ideale.
- Durata 10 s, ricampionati a **25 fps**, quindi **250 frame**.
- Annotazione: fino a **K = 10 oggetti** per video e **M = 3 punti** per oggetto.
- Composizione dei punti: il 26,1% su persone, il 23,4% su vestiti e il 50,4% su altri oggetti. Le categorie d'azione Kinetics coperte sono 532.
- Il numero di video può diminuire nel tempo, perché i video rimossi da YouTube vengono tolti anche dal dataset. Il README parla di "1000 video", il paper di 1.189.

### TAP-Vid-DAVIS (reale)
- **30 video** del validation set di **DAVIS 2017**, scelti perché difficili per il segment tracking.
- Spesso c'è un solo oggetto saliente, quindi l'annotazione usa **K = 5 oggetti** e **M = 5 punti** per oggetto.
- Annotato a **1080p** per avere più precisione, poi valutato a 256×256.
- È il dataset che il paper indica come **validation set** consigliato.

### TAP-Vid-Kubric (sintetico)
- Basato su **MOVi-E** di Kubric: fisica simulata con Bullet, rendering con Blender, circa 20 oggetti per scena.
- È il **dataset di training** del benchmark. Gli autori raccomandano di addestrare *solo* su Kubric.
- Il ground truth è esatto e si possono campionare punti a piacere: 256 query per video, bilanciate tra gli oggetti.
- Augmentation usata in training: crop con aspect ratio fino a 2:1, che conserva anche solo il 30% dei pixel.

### TAP-Vid-RGB-Stacking (sintetico)
- Ambiente robotico simulato di stacking: 50 episodi in cui un teleoperatore manipola forme geometriche (set "triplet-4", camera front-left).
- 30 punti per video: 20 su oggetti in movimento e 10 su oggetti statici o sullo sfondo. Vengono scelti tra 600 punti campionati uniformemente nel primo frame.
- È **molto difficile** perché gli oggetti sono **senza texture e simmetrici per rotazione** e il gripper li occlude spesso.

### Ground truth sintetico (Kubric, RGB-Stacking)
1. La query viene scelta in pixel space su un punto visibile.
2. Il punto viene riportato nel sistema di riferimento locale dell'oggetto (tramite depth map e trasformazione inversa dell'oggetto).
3. Per ogni frame viene trasformato in coordinate mondo con la posa nota dell'oggetto e poi proiettato nell'immagine.
4. **Occlusione**: la profondità del punto proiettato viene confrontata con la depth map renderizzata, usando il massimo dei 4 pixel vicini. Se il punto sta dietro di **oltre l'1%**, è marcato come occluso.

---

## 3. Pipeline di annotazione semi-automatica (dataset reali)

Hanno lavorato **15 annotatori** pagati a ore (crowdsourcing pool di Google), con review etica interna a DeepMind. In media servono **circa 3,3 ore di lavoro** per annotare 30 punti su una clip di 10 s.

### Le tre fasi
1. **Selezione degli oggetti.** L'annotatore sceglie fino a K oggetti, privilegiando quelli salienti, presenti a lungo, in movimento e che producono suono. Esclude liquidi, gas e oggetti trasparenti. Disegna un bounding box ogni 30 frame e aggiunge un'etichetta testuale.
2. **Annotazione dei punti.** Per ogni oggetto sceglie M punti e li segue frame per frame, marcando i frame in cui il punto non è visibile. Una traccia è composta da un punto ENTER, poi punti MOVE, poi un punto EXIT. Se il punto ricompare dopo un'occlusione si apre un nuovo segmento con lo stesso tag.
3. **Raffinamento iterativo.** Un secondo annotatore controlla e corregge. Si ripete finché l'ultimo annotatore è d'accordo con tutte le etichette; di solito servono 4–5 annotatori.

### Track assist con optical flow
Il cuore del metodo semi-automatico:
- Si calcola l'optical flow **RAFT** su tutto il video.
- Quando l'annotatore clicca un punto `p_s` al frame `s`, il punto viene propagato col flow (con interpolazione bilineare) fino all'ultimo frame.
- Quando clicca un secondo punto `p_t` al frame `t`, l'algoritmo cerca il percorso `ρ` che **minimizza la discrepanza con il flow**, con vincoli agli estremi `ρ_s = p_s` e `ρ_t = p_t`:

  $$\min_{\rho} \sum_{i=s}^{t-1} \big\| (\rho_{i+1} - \rho_i) - F(\rho_i) \big\|^2$$

  Il problema è non convesso e viene risolto come **shortest path su un grafo** (ricerca tipo Dijkstra).
- Se i due click distano **meno di 5 frame**, si usa una semplice interpolazione lineare, perché su intervalli così brevi il flow non aiuta.
- In media l'annotatore clicca circa 10,2 punti per segmento di traccia visibile, con un minimo di 2.

### Qualità delle annotazioni
**Test su video Kubric**, dove il ground truth è noto:
- Con il flow assist, oltre il 99% dei punti annotati è entro 8 px dal vero, il 96% entro 4 px e l'87% entro 2 px.
- Il tempo di annotazione scende del 28%, da 50 a 36 minuti per video.

| Metodo | AJ | <δ_avg | OA |
|---|---|---|---|
| Annotatori senza optical flow | 74,7 | 83,1 | 97,4 |
| Annotatori con optical flow | **81,4** | **90,0** | 96,9 |

**Accordo tra annotatori** (DAVIS, 650 punti ri-annotati da zero):
- Accordo del **95,5% sull'occlusione** e del **92,5% sulla posizione** entro 4 px.
- Differenza media tra due annotatori indipendenti: **circa 1,46 px** a 256×256.

Questi valori danno un'idea del **"tetto umano"** del benchmark.

---

## 4. Protocollo di valutazione

### Risoluzione
Le predizioni vengono valutate a **256×256** e le metriche sono misurate **in pixel a quella risoluzione**. Il codice ufficiale fa un *resize* diretto a 256×256, **senza preservare l'aspect ratio** e senza crop o padding. Una valutazione a piena risoluzione è ammessa ma costituisce una categoria separata, non confrontabile.

### Modalità di query
| Modalità | Definizione | Frame valutati (codice ufficiale) |
|---|---|---|
| **Query strided** (default del paper) | Ogni 5 frame, partendo dal frame 0, si crea una query per **ogni punto visibile** in quel frame. La stessa traccia può quindi essere interrogata più volte. | **Tutti i frame tranne quello della query**, compresi quelli **precedenti** (il tracking va anche all'indietro nel tempo) |
| **Query first** | Una sola query per traccia, nel **primo frame in cui il punto è visibile** | Solo i frame **strettamente successivi** alla query |

La modalità *first* è **più difficile**, perché la query è in media più lontana nel tempo dai frame da predire.

| Dataset (TAP-Net) | AJ strided / first | <δ_avg strided / first | OA strided / first |
|---|---|---|---|
| Kinetics | 46,6 / 38,5 | 60,9 / 54,4 | 85,0 / 80,6 |
| DAVIS | 38,4 / 33,0 | 53,1 / 48,6 | 82,3 / 78,8 |
| RGB-Stacking | 59,9 / 53,5 | 72,8 / 68,1 | 90,4 / 86,3 |

> **Per il progetto:** bisogna dichiarare sempre la modalità usata. I numeri *strided* e *first* non sono confrontabili tra loro.

### Regole del benchmark
- Fare training solo su Kubric e usare DAVIS come validation. Kinetics e RGB-Stacking servono solo come test.
- La predizione per una query **non deve dipendere dalle altre query** del batch. Il README lo richiede, ma il codice non lo verifica.

---

## 5. Metriche

Nel paper le metriche sono definite a parole. Le formule qui sotto riproducono il codice ufficiale `compute_tapvid_metrics`.

**Notazione**, per una query e un frame valutato:
- `p̂`: posizione predetta; `p`: posizione ground truth;
- `v`: visibile nel GT; `v̂`: predetto visibile;
- `E`: insieme dei frame valutati, che dipende dalla modalità di query (sezione 4).

Le soglie sono **δ ∈ {1, 2, 4, 8, 16} pixel** (a 256×256), cioè δ^x = 2^x per x = 0…4. Il confronto è **stretto**: `‖p̂ − p‖² < δ²`.

### 5.1 Occlusion Accuracy (OA)
Accuratezza di classificazione del flag di visibilità su tutti i frame valutati:

$$\text{OA} = \frac{\big|\{\, \hat v = v \,\}\big|}{|E|}$$

Nella Tab. 3 del paper la colonna si chiama "OA", mentre la didascalia parla di "AO". È la stessa metrica.

### 5.2 Position accuracy `<δ^x` e `<δ_avg`
È la frazione di punti **visibili nel GT** predetti entro δ pixel, simile al PCK. **Ignora** la predizione di occlusione: conta solo la posizione.

$$<\!\delta = \frac{\big|\{\, v \wedge \|\hat p - p\| < \delta \,\}\big|}{\big|\{\, v \,\}\big|}
\qquad
<\!\delta_{avg} = \frac{1}{5}\sum_{\delta \in \{1,2,4,8,16\}} <\!\delta$$

### 5.3 Jaccard a soglia δ e Average Jaccard (AJ)
Questa metrica valuta **insieme posizione e occlusione**:
- **TP**: punto visibile nel GT, predetto visibile ed entro δ.
- **FP**: punto predetto visibile, ma occluso nel GT **oppure** oltre δ.
- **FN**: punto visibile nel GT, ma predetto occluso **oppure** oltre δ.

$$J_\delta = \frac{TP}{TP + FP + FN}
\qquad
\text{AJ} = \frac{1}{5}\sum_{\delta \in \{1,2,4,8,16\}} J_\delta$$

**Dettaglio del codice.** Il denominatore è calcolato come `#visibili_GT + FP`, perché `TP + FN = #visibili_GT`. Ne segue che un punto visibile, predetto visibile ma **lontano**, viene contato **due volte**: una come FP e una come FN. Dichiarare visibile un punto mal localizzato è quindi penalizzato più che dichiararlo occluso.

Le metriche si combinano così:
- **AJ** è la metrica principale e premia chi azzecca sia la posizione sia la visibilità.
- **<δ_avg** misura solo la precisione di localizzazione.
- **OA** misura solo la stima di visibilità.

### 5.4 Aggregazione
Per ogni **video**, numeratore e denominatore vengono sommati su tutte le query e su tutti i frame valutati, ottenendo un rapporto per video. La metrica finale del benchmark è la **media semplice sui video**, moltiplicata per 100.

---

## 6. Il baseline proposto: TAP-Net

È il primo modello end-to-end per TAP. Si basa su un **cost volume** ed è addestrato **solo su Kubric**.

### Architettura
1. **Backbone**: una **TSM-ResNet-18** applicata frame per frame. Il Temporal Shift Module è attivo solo nei primi due layer; sia una versione puramente per-frame sia una TSM completa funzionavano peggio. Output: una feature map con 256 canali.
2. **Feature della query**: `F_q` si ottiene per interpolazione bilineare della feature map nel punto `(x_q, y_q, t_q)`.
3. **Cost volume**: per ogni frame `t` e posizione `(i, j)`:

   $$C_{q,i,j,t} = \text{ReLU}\big(F_q^\top F_{i,j,t}\big)$$

4. **Testa**, applicata indipendentemente a ogni frame, dopo una Conv 3×3 con 16 canali e ReLU:
   - **Occlusione**: Conv 3×3 stride 2 (32 canali), average pooling, Linear (16), ReLU, Linear, che produce **un logit**.
   - **Posizione**: Conv 3×3 con 1 canale, spatial softmax `S`, poi un **soft-argmax locale**: si prende l'argmax e si calcola la media pesata delle coordinate della griglia solo entro un raggio τ (tipicamente 5 celle):

   $$\hat p_{q,t} = \frac{\sum_{i,j} \mathbb{1}\big(\|(\hat\imath,\hat\jmath)-(i,j)\|<\tau\big)\, S_{q,i,j,t}\, G_{i,j}}{\sum_{i,j} \mathbb{1}\big(\|(\hat\imath,\hat\jmath)-(i,j)\|<\tau\big)\, S_{q,i,j,t}}$$

   Secondo gli autori il soft-argmax costringe la rete a fare **matching** invece di memorizzare pattern di moto.

### Loss
$$\mathcal{L} = \sum_t (1 - o_t)\, L_H(\hat p_t, p_t) \;-\; \lambda \big[\, o_t \log \hat o_t + (1-o_t)\log(1-\hat o_t) \,\big]$$

- `L_H` è la **Huber loss**, applicata solo ai frame visibili, su coordinate riscalate in [−1, 1]. La soglia Huber è 1/32, che corrisponde a circa 4 px a 256×256.
- Il secondo termine è una **binary cross-entropy** sull'occlusione, con **λ = 100**, per compensare la scala molto più piccola della Huber.

### Training
- 64 core TPU-v3, 4 video per core, **50.000 step**, circa 24 h per run.
- Adam(W) con β1 = 0,9 e β2 = 0,95, weight decay 1e-2, LR di picco 2e-3 con schedule coseno e 5.000 step di warmup.
- Iperparametri scelti guardando il transfer su DAVIS.

### Ablation (Kinetics, query strided)
| Variante | AJ | <δ_avg | OA |
|---|---|---|---|
| **Modello completo** | **46,6** | **60,9** | 85,0 |
| ResNet-18 senza TSM | 46,0 | 60,7 | 85,8 |
| TSM su tutti i layer | 45,4 | 60,1 | 83,7 |
| Senza soft-argmax | 45,8 | 59,0 | 84,6 |

---

## 7. Baseline confrontati e risultati

### Metodi
- **COTR**: correspondence transformer addestrato su MegaDepth. Accoppia il frame della query con ogni altro frame; l'occlusione si stima con la cycle-consistency (occluso se il ritorno dista più di 48 px). È lento, circa 1 s per coppia di frame, quindi su Kinetics è stato valutato solo su un sottoinsieme.
- **Kubric-VFS-Like**: feature contrastive ispirate a VFS, addestrate su Kubric. Usa dot product con la query, poi soft-argmax; occlusione tramite cycle-consistency.
- **RAFT**: optical flow integrato frame dopo frame, con interpolazione bilineare. I punti che escono dal frame sono marcati occlusi. Non ha **nessun meccanismo di recupero**, quindi la deriva si accumula.
- **PIPs**: lavora su chunk di 8 frame concatenati, in avanti e all'indietro, con soglia di occlusione 0,5. È molto lento (oltre 30 minuti per un video da 250 frame), quindi su Kinetics è stato valutato su 167 video.

### Risultati principali (Tab. 3, query strided, 256×256)

| Metodo | Kinetics AJ / <δ_avg / OA | Kubric AJ / <δ_avg / OA | DAVIS AJ / <δ_avg / OA | RGB-Stacking AJ / <δ_avg / OA |
|---|---|---|---|---|
| COTR | 19,0* / 38,8* / 57,4* | 40,1 / 60,7 / 78,5 | 35,4 / 51,3 / 80,2 | 6,8 / 13,5 / 79,1 |
| Kubric-VFS-Like | 40,5 / 59,0 / 80,0 | 51,9 / 69,8 / 84,6 | 33,1 / 48,5 / 79,4 | 57,9 / 72,6 / **91,9** |
| RAFT | 34,5 / 52,5 / 79,7 | 41,2 / 58,2 / 86,4 | 30,0 / 46,3 / 79,6 | 44,0 / 58,6 / 90,4 |
| PIPs | 35,1 / 54,8 / 77,1 | 59,1 / 74,8 / 88,6 | **42,0 / 59,4** / 82,1 | 37,3 / 51,0 / 91,6 |
| **TAP-Net** | **46,6 / 60,9 / 85,0** | **65,4 / 77,7 / 93,0** | 38,4 / 53,1 / **82,3** | **59,9 / 72,8** / 90,4 |

\* = valutato su un sottoinsieme casuale di Kinetics, perché il metodo era troppo lento per l'intero dataset.

### Conclusioni degli autori
- TAP-Net batte nettamente i baseline precedenti ed è competitivo con PIPs.
- **PIPs è il migliore su DAVIS** in AJ e <δ_avg, ma va male su Kinetics e RGB-Stacking. La spiegazione è che PIPs è **online**: cerca il punto vicino all'ultima stima, quindi fallisce con occlusioni più lunghe di 8 frame e con i tagli di scena, frequenti nei video YouTube.
- PIPs su DAVIS a piena risoluzione (1080p) passa da AJ 42,0 a 48,6. Il confronto non è equo, perché la piena risoluzione è una categoria separata.
- **JHMDB** (pose tracking): fare fine-tuning di TAP-Net su Kinetics migliora anche JHMDB, mentre farlo su JHMDB peggiora molto tutti gli altri dataset. Gli autori considerano il task JHMDB mal posto, perché vengono annotate anche le articolazioni occluse.

---

## 8. Limiti dichiarati

- Non gestisce **liquidi, gas e oggetti trasparenti**, né in generale punti non identificabili da un solo pixel.
- Le annotazioni reali non sono perfette: gli annotatori si limitano a punti testurizzati e commettono errori occasionali.
- I dati reali sono pensati **solo per la valutazione**, non per il training.
- Alcune query possono essere **ambigue**, per esempio vicino ai bordi di occlusione o dietro oggetti traslucidi.
- Le prestazioni su Kubric possono **non correlare** con quelle sui dati reali (domain overfitting).
- RGB-Stacking è molto difficile per i metodi basati sull'aspetto, a causa degli oggetti senza texture e simmetrici.
- La valutazione a piena risoluzione non è confrontabile con quella standard a 256×256.

---

## 9. Note pratiche per il progetto (dal README e dal codice ufficiale)

- **Download**: i file pickle sono su `storage.googleapis.com/dm-tapnet/`: `tapvid_davis.zip`, `tapvid_rgb_stacking.zip` e `tapvid_kinetics.zip`. Quest'ultimo contiene solo le etichette in CSV: i video vanno scaricati da Kinetics-700-2020 e processati con `generate_tapvid.py`.
- **Formato DAVIS**: un dict `{nome_video: {...}}`. Il codice legge le chiavi `'video'` (uint8 `[T, H, W, 3]`), `'points'` (float32 `[N, T, 2]` in **`[x, y]` normalizzate in [0, 1]**) e `'occluded'` (bool `[N, T]`). Il README usa nomi diversi ("frames", "occlusions"): conviene fidarsi del codice. RGB-Stacking ha lo stesso formato, ma come lista invece che come dict.
- **Attenzione all'ordine delle coordinate**: le query sono **`[t, y, x]`**, mentre le tracce sono **`[x, y]`**.
- **Pipeline del codice ufficiale**:
  1. resize dei frame a 256×256 e normalizzazione dei pixel in [−1, 1];
  2. scala dei punti normalizzati per (W, H), che li porta in **pixel a 256×256**;
  3. costruzione delle query con `sample_queries_first` / `sample_queries_strided` (stride 5);
  4. calcolo delle metriche con `compute_tapvid_metrics(query_points, gt_occluded, gt_tracks, pred_occluded, pred_tracks, query_mode)`.
- Il modulo `evaluation_datasets.py` dipende solo da numpy: conviene **riusare direttamente `compute_tapvid_metrics`** per avere numeri confrontabili con la letteratura (Q6 del progetto: AJ, <δ_avg, OA).
- **Conseguenza per i metodi che non stimano l'occlusione** (per esempio LK puro o matching DINOv3): se predicono sempre "visibile", OA corrisponde alla frazione di punti visibili e i punti mal localizzati abbassano AJ due volte (FP + FN). Per questo conviene aggiungere un criterio di visibilità, per esempio una soglia sulla similarità delle feature o un controllo forward-backward.

---

## 10. Punti poco chiari o incoerenti nelle fonti

- **Numero di video Kinetics**: 1.189 nel paper, "1000" nel README. Dipende dai video ancora disponibili su YouTube.
- La corrispondenza δ^x = 2^x px è implicita negli esempi dell'appendice (δ0 = 1 px, δ1 = 2 px) e confermata dal codice (`[1, 2, 4, 8, 16]`), ma il testo del paper non la esplicita.
- Le docstring di `sample_queries_*` parlano di coordinate in [−1, 1], ma il codice lavora in pixel. Le docstring sono obsolete.
- Il paper usa sia "OA" sia "AO" per la stessa metrica.
- La convenzione pixel-centro vs pixel-angolo non è dichiarata. Il codice scala per W e H (non per W−1 e H−1), il che suggerisce coordinate continue *(inferenza)*.
