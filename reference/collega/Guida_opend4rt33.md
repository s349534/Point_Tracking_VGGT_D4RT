# Guida completa: come funziona OpenD4RT e come è stato adattato al 2D

## 1. Da dove arrivano i link e le informazioni?

Tutto parte dal **PDF del progetto** (project_3_Tracking_AML2026.pdf), nella sezione **4. Essential code links** (pagina 6):

- Il repository ufficiale del paper *D4RT* (CVPR 2026) non è stato rilasciato dagli autori originali.

- Per questo motivo, la traccia del progetto fornisce esplicitamente il link a un'implementazione open-source alternativa: **[https://github.com/Lijiaxin0111/Open-d4rt](https://github.com/Lijiaxin0111/Open-d4rt)**.

Una volta clonata quella repository su Colab, **tutte le informazioni successive sono state ricavate leggendo i file interni della repository stessa** (non erano scritte nel PDF del progetto):

1.  Dal **README.md** della repo GitHub abbiamo trovato il link ai pesi pre-addestrati caricati su Hugging Face (Lijiaxin0111/OpenD4RT) e abbiamo scoperto che esistono due modelli: uno addestrato su clip da **32 frame** (OpenD4RT_32CLIP_9Dataset_NoAUG) e uno su **48 frame** (OpenD4RT_48CLIP_9Mix_NoCropAUG). Abbiamo scelto quello da 32 frame perché i nostri video hanno 25 frame e rientrano tutti in un singolo passaggio senza dover spezzare il video.

2.  Dai file sorgente **infer_track_3d.py**, **src/eval/tasks.py** e **checkpoints/.../model.yaml** abbiamo scoperto come è fatto internamente il modello e quali output restituisce.

## 2. Cosa facevano quei comandi da terminale (ls, cat, head, tail)?

Quando abbiamo clonato Open-d4rt, non sapevamo ancora come chiamare il modello dal nostro codice Python perché non c'era una documentazione separata. Quei comandi servivano semplicemente ad aprire e leggere i file della repository come se li aprissi nel Blocco Note:

- **!ls -la /content/Open-d4rt** e **!ls -la /content/Open-d4rt/checkpoints**: elencano i file e le cartelle presenti. Ci hanno mostrato che esistevano gli script infer_track_3d.py e eval_track3d_in_worldtrack.py e la cartella checkpoints.

- **!cat /content/Open-d4rt/README.md**: stampa tutto il contenuto del file README.md. Da lì abbiamo preso il comando per scaricare opend4rt.ckpt e model.yaml da Hugging Face.

- **!head -n 120 infer_track_3d.py** e **!tail -n +121 ...**: leggono rispettivamente le prime 120 righe e le righe dalla 121 in poi dello script di inferenza. Servivano a capire come la repo prepara i frame video e i *query points* prima di passarli alla rete.

- **!cat /content/Open-d4rt/src/eval/tasks.py**: mostra la funzione \_run_model_for_queries, cioè il punto esatto in cui la rete neurale viene eseguita e restituisce il dizionario con i risultati.

- **!cat .../model.yaml**: mostra il file di configurazione dell'architettura (risoluzione immagine 256x256, lunghezza clip 32 frame, dimensione degli embedding, ecc.).

## 3. Come funziona internamente D4RT / OpenD4RT (da sapere per l'orale)

A differenza dei tracker 2D classici (come CoTracker3) che seguono un punto di frame in frame costruendo volumi di correlazione, **D4RT** (*Dynamic 4D Reconstruction and Tracking*) è un modello *feedforward* basato su Transformer che **ricostruisce l'intera scena dinamica 3D nel tempo** e risponde a singole interrogazioni (*query*).

L'architettura si divide in **due blocchi principali** (letti da model.yaml e src/eval/tasks.py):

1.  **Video Encoder spazio-temporale (vit_video / ViT-g):**

    - Prende in ingresso l'intero clip video ridimensionato a $256 \times 256$ (nel nostro caso i 25 frame campionati da TAP-Vid, più un token con l'*aspect ratio* originale per non perdere le proporzioni reali della scena).

    - Divide il video in patch spazio-temporali ($2 \times 16 \times 16$) e, tramite 40 layer di attention alternata (locale per singolo frame e globale su tutto il video), comprime l'intero video in una **memoria latente globale della scena 4D** (encode_video).

2.  **Query Decoder tramite Cross-Attention (transformer_cross_attention):**

    - Per tracciare un punto, non serve rielaborare il video: si interroga la memoria latente tramite decode_queries passando una **query a 5 coordinate**:

$$\left( u,v,t_{\text{src}},t_{\text{tgt}},t_{\text{cam}} \right)$$

dove:

- $(u,v) \in \lbrack 0,1\rbrack^{2}$ sono le coordinate normalizzate del punto nel frame di partenza;

- $t_{\text{src}}$ è il frame di partenza (per noi sempre $t_{\text{src}} = 0$, perché TAP-Vid usa query_mode="first");

- $t_{\text{tgt}} \in \left\{ 0,\ldots,24 \right\}$ è il frame target in cui vogliamo sapere dov'è finito il punto;

- $t_{\text{cam}}$ è il sistema di riferimento della camera in cui esprimere le coordinate 3D (nel nostro script t_cam = t_tgt, cioè le coordinate locali della camera al frame target).

- Le coordinate $(u,v)$ vengono codificate con **Fourier features** (8 bande) e arricchite con una patch RGB locale $9 \times 9$ attorno al punto iniziale.

- Il decoder (8 layer di cross-attention) legge la memoria della scena e produce **13 valori in uscita** per ogni query:

  - xyz_3d (3 valori): posizione $(X,Y,Z)$ nello spazio 3D;

  - **uv_2d (2 valori): posizione 2D** $(u,v)$ **riproiettata sul piano immagine normalizzata in** $\lbrack 0,1\rbrack$;

  - **visibility (1 valore): logit di visibilità del punto**;

  - displacement (3), normal (3), confidence (1).

## 4. Come abbiamo adattato OpenD4RT al benchmark 2D (Risposta a Q3)

Nel punto 3.3 della traccia viene chiesto come trasformare l'output 3D di D4RT in traiettorie 2D per valutarlo su TAP-Vid.

Leggendo il codice di Open-d4rt (model.yaml e tasks.py), abbiamo scoperto che **il decoder di OpenD4RT include già una head dedicata alle coordinate immagine 2D (uv_2d) e una head di visibilità (visibility)**, addestrate congiuntamente alla ricostruzione 3D (senza dover stimare manualmente le intrinseche di camera $f_{x},f_{y},c_{x},c_{y}$ per riproiettare xyz_3d sul piano immagine).

La pipeline che abbiamo implementato nel nostro script fa questi 5 passaggi per ciascuno dei 30 video di subset_2d.json:

1.  **Preprocessing:** estrae gli stessi 25 frame equidistanti usati per tutte le altre baseline, calcola l'*aspect ratio* nativo $W_{\text{orig}}/H_{\text{orig}}$ e ridimensiona i frame a $256 \times 256$ come richiesto dal model.yaml di OpenD4RT.

2.  **Costruzione delle query:** seleziona i punti visibili al frame $0$ (~occluded\[:, 0\]), normalizza le loro coordinate $\left( x_{0},y_{0} \right)$ in $\lbrack 0,1\rbrack$ e genera tutte le coppie $\left( u,v,t_{\text{src}} = 0,t_{\text{tgt}} = t,t_{\text{cam}} = t \right)$ per ogni $t \in \left\{ 0,\ldots,24 \right\}$.

3.  **Inferenza (\_infer_tracks):** codifica i 25 frame in un unico pass (poiché $25 \leq 32$, la finestra massima del checkpoint) e decodifica tutte le query in blocchi (query_chunk_size=4096).

4.  **Conversione nel formato TAP-Vid:**

    - Prende tracks_uv_norm in $\lbrack 0,1\rbrack$ e lo moltiplica per 256.0 per portarlo sulla griglia standard $256 \times 256$ di valutazione TAP-Vid.

    - Applica la sigmoide ai logit di visibility con soglia $0.5$ (pred_occ = ~(sigmoid(logits) \> 0.5)) per ottenere la maschera booleana di occlusione.

5.  **Calcolo metriche:** passa predizioni e ground truth a compute_tapvid_metrics(..., query_mode="first") ottenendo **AJ = 30.42%**, $\delta_{\text{avg}}$ **= 44.59%** e **OA = 77.12%**.

*(Nota tecnica sul caricamento del modello: il file opend4rt.ckpt pesa 14 GB perché contiene anche gli stati dell'ottimizzatore; per non saturare i 12.7 GB di RAM di Colab abbiamo usato torch.load(..., mmap=True) istanziando prima il modello vuoto direttamente su GPU).*

## 5. Perché ottiene 30.42% di AJ (meglio di VGGT e DINOv3, ma sotto CoTracker3)?

Se la professoressa ti chiede di commentare questo risultato nella tabella **Q6**:

- **Battaglia vinta contro VGGT (18.18%) e DINOv3 (27.44%):** a differenza di VGGT (pensato per scene multi-view prevalentemente statiche) e di DINOv3 (che confronta frame singoli senza memoria temporale), OpenD4RT ragiona sull'intero volume spazio-temporale dei 25 frame e ha una head esplicita per le occlusioni (OA = 77.12%).

- **Perché resta dietro a CoTracker3 (60.36%):**

  1.  **Risoluzione spaziale grossolana:** OpenD4RT lavora su immagini ridimensionate a $256 \times 256$ divise in patch $16 \times 16$ (quindi solo $16 \times 16$ token spaziali per frame), perdendo i dettagli fini necessari per una localizzazione sub-pixel.

  2.  **Obiettivo di training 3D:** la rete è ottimizzata principalmente per la consistenza geometrica 3D globale della scena; nelle sequenze ad altissima velocità e forte deformazione non rigida (come DAVIS/dance-twirl o DAVIS/parkour), la traiettoria 2D tende a essere eccessivamente regolarizzata rispetto ai movimenti rapidi degli arti.
