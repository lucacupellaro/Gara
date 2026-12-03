# Documentazione tecnica

**Lazio · prezzi delle case, rischio e territorio**
Stato al 3 dicembre 2026, ramo `webapp-previsioni`, più l'assistente LLM.

1. [Panoramica](#1-panoramica)
2. [Fonti e dataset](#2-fonti-e-dataset)
3. [Pipeline dei dati](#3-pipeline-dei-dati)
4. [Indicatori territoriali](#4-indicatori-territoriali)
5. [Clustering](#5-clustering)
6. [Previsione del prezzo al m²](#6-previsione-del-prezzo-al-m²)
7. [Web app](#7-web-app)
8. [Assistente LLM](#8-assistente-llm)
9. [Costi operativi e scelte di architettura](#9-costi-operativi-e-scelte-di-architettura)
10. [Limiti noti](#10-limiti-noti)
11. [Componenti provati e rimossi](#11-componenti-provati-e-rimossi)
12. [Riprodurre i risultati](#12-riprodurre-i-risultati)

---

## 1. Panoramica

Il progetto è una web app statica che incrocia, per le **1.518 zone OMI** e i **378 Comuni** del Lazio:

- le **quotazioni immobiliari** dell'Osservatorio del Mercato Immobiliare (OMI);
- la **pericolosità** idraulica, da frana e sismica;
- l'**accessibilità ai servizi** essenziali, presa da OpenStreetMap.

Su questi dati costruisce due prodotti analitici:

| Prodotto | Metodo | Unità | Script |
|---|---|---|---|
| Cluster del territorio | K-means su tre blocchi pesati: prezzi, rischi, servizi | zone OMI (k = 6) | `scripts/cluster_territorio.py` |
| Previsione del prezzo al m² a 1–5 anni | Gradient boosting quantile e bande conformal (CQR) | zone OMI e Comuni | `pipeline/build_previsioni.py` |
| Assistente in linguaggio naturale | LLM (DeepSeek o locale) con 13 tool che interrogano i dati del progetto | zone OMI, Comuni, servizi | `server/` |

Mappa, cluster e previsioni non hanno bisogno di un backend: tutti i calcoli avvengono offline negli script Python, che scrivono file JSON in `webapp/data/`, e la pagina li legge e basta. L'unica parte con un server è l'**assistente** (sezione 8): `server/app.py` serve gli stessi file statici e in più l'API `/api/chat`, che tiene la chiave dell'LLM lontana dal browser. Senza server la pagina funziona lo stesso, con l'assistente segnato come non disponibile.

```
 fonti esterne                 script (offline)                     webapp/data/              pagina
 ─────────────                 ────────────────                     ────────────              ──────
 OMI (GEOPOI)  ──► scripts/omi_lazio.py ──► omi.sqlite ──► webapp/build_data.py ──► omi.json, zones.geojson ─┐
 OSM (Geofabrik) ► scripts/extract_osm_lazio.py ─┐                                                           │
 ISPRA idraulica ────────────────────────────────┼► scripts/build_territorio.py ──► territorio.json, layers/ ├► index.html
 ISPRA frane PAI ────────────────────────────────┤                                                           │  (Leaflet)
 Classif. sismica ───────────────────────────────┘   scripts/cluster_territorio.py ──► cluster_*.json ───────┤
                                                     pipeline/build_previsioni.py ──► previsioni.json ───────┘

 browser ── POST /api/chat ──► server/app.py ──► LLM (DeepSeek / locale) ◄──► server/tools.py ──► omi.sqlite, CSV indicatori,
                                                                                                  servizi OSM, cluster, previsioni
```

---

## 2. Fonti e dataset

### 2.1 Fonti usate nella web app

| # | Fonte | Ente | Cosa usiamo | Formato e versione | Licenza |
|---|---|---|---|---|---|
| 1 | **Quotazioni OMI** | Agenzia delle Entrate | prezzi di compravendita e affitto (min/max €/m²) per zona, tipologia, stato conservativo e semestre; perimetri delle zone | servizio GEOPOI (`www1.agenziaentrate.gov.it/servizi/geopoi_omi/`): tabelle HTML e GeoJSON | CC BY 4.0 |
| 2 | **Mosaicatura della pericolosità idraulica** | ISPRA | aree a pericolosità elevata (P3, HPH), media (P2, MPH) e bassa (P1, LPH) | shapefile nazionale 2020, EPSG:3035 | CC BY 4.0 |
| 3 | **Mosaicatura della pericolosità da frana PAI** | ISPRA | classi P4, P3, P2, P1 e aree di attenzione (AA) | file geodatabase nazionale 2024, EPSG:32632 | CC BY 4.0 |
| 4 | **Classificazione sismica dei Comuni** | Regione Lazio | zona sismica di ogni Comune (1, 2A, 2B, 3A, 3B; alcuni Comuni, come Roma, hanno sottozone, ad esempio "2A-3A-3B") | CSV `classificazione_sismica_lazio_2025.csv` (separatore `;`) | dato pubblico |
| 5 | **OpenStreetMap** | contributori OSM, estratti Geofabrik | confini comunali (`admin_level=8`, `ref:ISTAT` 056–060) e 18 categorie di servizi | `.osm.pbf` Geofabrik del 1/12/2026 (`italy-261201` o `centro-261201`) | ODbL |
| 6 | **Mappa di base** | Esri | tile raster World Light Gray / Dark Gray Canvas | servizio ArcGIS Online | termini Esri |

### 2.2 Dataset derivati

| File | Righe | Contenuto |
|---|---|---|
| `dataset/omi_lazio/omi.sqlite` | — | database del download OMI, riprendibile (tabelle `quotes`, `avail`, `quotes_done`, `comuni`) |
| `webapp/data/omi.json` | 1.518 zone, 19 semestri | quotazioni compatte; ogni riga è `[semestre, tipologia, stato, prevalente, compr_min, compr_max, compr_superficie, loc_min, loc_max, loc_superficie]` |
| `webapp/data/zones.geojson` | 1.518 | perimetri delle zone OMI del 2026-S1, semplificati con Douglas-Peucker a 4 m |
| `webapp/data/territorio.json` | 378 Comuni, 1.518 zone | 63 indicatori per unità (vedi sezione 4) |
| `webapp/data/layers/*.geojson` | — | layer di rischio semplificati a 12 m (idraulica 1.215 / 1.290 / 980 poligoni, frane 6.056 / 4.660 / 2.416 / 3.955 / 5.349) e confini comunali |
| `webapp/data/cluster_zone.json` | 1.507 zone | assegnazione ai cluster (k = 6), profili, silhouette, PCA |
| `webapp/data/previsioni.json` | 1.197 zone, 373 Comuni | storico e previsione con le bande, backtest |

### 2.3 Copertura temporale OMI usata

- **Semestri:** 19, dal 2017-S1 al 2026-S1. Lo script di download arriva fino al 2006-S1, ma la web app parte dal 2017.
- **Semestre parziale:** il 2017-S1 è completo al 71%, cioè il download copre il 71% delle zone. È segnato con `*` nei grafici e gestito a parte nelle mediane comunali (sezione 6.6).
- **Perimetri:** quelli del 2026-S1. Le quotazioni dei semestri precedenti sono agganciate per codice zona.

---

## 3. Pipeline dei dati

| Passo | Script | Input | Output | Note |
|---|---|---|---|---|
| 1 | `scripts/omi_lazio.py` | servizio GEOPOI | `omi.sqlite` | download riprendibile, con rate limit (`--rps`) e pochi worker; procede dal semestre più recente all'indietro; usa solo la libreria standard |
| 2 | `webapp/build_data.py` | `omi.sqlite` | `omi.json`, `zones.geojson` | semplifica i perimetri; marca lo stato prevalente (in OMI, il nome dello stato in MAIUSCOLO) |
| 3 | `scripts/extract_osm_lazio.py` | `.osm.pbf` | `osm_comuni_lazio.geojson`, `osm_servizi_lazio.csv` | i servizi sono estratti in un riquadro con circa 20 km di margine, così le distanze dei Comuni di confine tengono conto anche dei servizi appena fuori regione |
| 4 | `scripts/build_territorio.py` | passi 1 e 3, ISPRA, classificazione sismica | `territorio.json`, `layers/`, CSV degli indicatori | calcoli metrici in UTM 33N (EPSG:32633) |
| 5 | `scripts/cluster_territorio.py` | passi 1 e 4 | `cluster_zone.json` | sezione 5; `make data` usa `--unit zone --k 6` (`CLUSTER_ARGS` nel Makefile) |
| 6 | `pipeline/build_previsioni.py` | `omi.json`, `territorio.json` | `previsioni.json` | sezione 6, circa 30 secondi |

Comandi: `make data` esegue i passi 2–6, saltando quelli già aggiornati; `make omi` esegue il download; `make previsioni` esegue solo il passo 6.

---

## 4. Indicatori territoriali

`scripts/build_territorio.py` calcola gli stessi indicatori per due unità: il **Comune** e la **zona OMI**.

**Punto di riferimento** da cui si misurano le distanze:
- **Comune:** il municipio OSM, se cade dentro il Comune; altrimenti un punto interno al poligono (`representative_point`).
- **Zona OMI:** un punto interno al poligono della zona.

**Le tre famiglie di indicatori**, per ogni classe di pericolosità e categoria di servizio:

| Indicatore | Definizione |
|---|---|
| `pct_<classe>` | % della superficie dell'unità coperta dalla classe: area dell'intersezione tra l'unione dei poligoni e l'unità, divisa per l'area dell'unità |
| `n_<classe>` | numero di poligoni di rischio che toccano l'unità, oppure numero di servizi contenuti nell'unità |
| `km_<classe>` | distanza in km dal punto di riferimento all'elemento più vicino; vale 0 se il punto è dentro un'area a rischio |

**Classi e categorie**
- **Idraulica:** P3, P2, P1.
- **Frana:** P4, P3, P2, P1, AA.
- **Sismica:**
  - `zona_sismica` è la zona così come la riporta la fonte;
  - `zona_sismica_max` è la classe più pericolosa tra le sottozone del Comune;
  - `km_sisma_<z>` è la distanza dal Comune più vicino in zona `<z>`;
  - `n_comuni_sisma_<z>_20km` conta i Comuni in zona `<z>` entro 20 km.

  La zona OMI eredita la classificazione del suo Comune.
- **Servizi (18 categorie OSM):** ospedale, pronto soccorso, clinica/medico, farmacia, defibrillatore, scuola dell'infanzia, scuola, università, stazione ferroviaria, fermata bus, supermercato, alimentari, polizia, vigili del fuoco, municipio, ufficio postale, banca, distributore di carburante.

  Le aree, ad esempio il perimetro di un ospedale, sono ridotte al loro centroide. I tag OSM usati per ogni categoria sono in `SERVICES` dentro `extract_osm_lazio.py`.

---

## 5. Clustering

**Obiettivo:** raggruppare zone e Comuni che si somigliano contemporaneamente per **mercato**, **rischio** e **servizi**, e dare a ogni gruppo un'etichetta leggibile.

**Cosa usa la web app:** solo il clustering delle **zone OMI con k = 6**, fissato con `--unit zone --k 6`. Il clustering dei Comuni (k = 4) resta descritto qui come analisi, ma non è più generato da `make data` né mostrato nella mappa (sezione 11). Lo script lo produce ancora con `--unit comuni`.

### 5.1 Variabili (19, in tre blocchi)

| Blocco | Variabili | Trasformazione |
|---|---|---|
| **Prezzi (3)** | `log_vendita` (log del prezzo di vendita residenziale), `rendimento` (affitto × 12 / vendita × 100), `crescita_annua` (tasso composto annuo del prezzo di vendita dal 2021-S1 al 2026-S1) | logaritmo sul prezzo |
| **Rischi (7)** | `pct_idro_P3`, `pct_idro_P1`, `pct_frana_P4`, `pct_frana_P3`, `lkm_idro_P3`, `lkm_frana_P4`, `sisma` (ordinale: 3B = 0 … 1 = 4, classe più alta del Comune) | log(1 + km) sulle distanze |
| **Servizi (9)** | distanza da ospedale, pronto soccorso, farmacia, scuola, supermercato, alimentari, stazione, fermata bus, ufficio postale | log(1 + km) |

**Come si sceglie il prezzo di una zona**
- Si usa il prezzo delle **abitazioni civili** nello stato prevalente.
- **Se manca:** si usano le abitazioni di tipo economico o le ville e villini, riportate alla scala delle civili con il rapporto mediano osservato nelle zone che hanno entrambe le tipologie.
- **Se manca anche quello:** si usa la mediana delle zone dello stesso Comune.
- **Rendimento o crescita mancanti:** mediana del Comune, poi della provincia.
- Le unità con valori imputati sono marcate (`imputato`).

Per i **Comuni** il prezzo è la mediana delle zone OMI del Comune.

### 5.2 Pre-elaborazione e pesi

1. **Winsorizzazione** di ogni variabile all'1° e 99° percentile, per limitare l'effetto dei valori estremi.
2. **Standardizzazione** z-score: media 0, deviazione standard 1.
3. **Peso per blocco:** ogni variabile è moltiplicata per w_blocco / √(numero di variabili del blocco). Così ognuno dei tre blocchi conta allo stesso modo, indipendentemente da quante variabili contiene. Con i pesi di default, 1 / 1 / 1, il blocco servizi (9 variabili) non domina il blocco prezzi (3 variabili). I pesi si cambiano con `--w-prezzi`, `--w-rischi` e `--w-servizi`.
4. **Esclusioni:** le unità con almeno una variabile mancante dopo l'imputazione restano fuori. Sono 11 zone su 1.518 e 5 Comuni su 378.

### 5.3 Modello e scelta di k

- **Algoritmo:** K-means con `n_init = 20` e `random_state = 0`.
- **Scelta di k:** si prova ogni k da 4 a 8 e si tiene quello con la **silhouette** più alta. La silhouette è calcolata su un campione di al massimo 3.000 punti. Il limite di 8 è il numero di colori categoriali disponibili nella mappa.
- **Numerazione:** i cluster sono ordinati per prezzo mediano decrescente, quindi il cluster 1 è il più caro.
- **Etichette automatiche:** dipendono dalla media standardizzata di ogni blocco nel cluster.
  - **Prezzi:** alti se sopra +0,5, bassi se sotto −0,5.
  - **Crescita:** in crescita se la mediana supera +1%/anno, in calo se è sotto −1%/anno.
  - **Servizi:** vicini o lontani con la stessa soglia di ±0,5.
  - **Rischio:** compaiono fino a due componenti di rischio con valore oltre +0,4; se il valore massimo è sotto −0,3 l'etichetta è "rischio basso".
- **Visualizzazione:** una PCA a 2 componenti, salvata ma non usata per il clustering.

**Silhouette per k:**

| k | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| zone OMI | 0,152 | 0,163 | **0,183** | 0,148 | 0,139 |
| Comuni | **0,198** | 0,160 | 0,147 | 0,151 | 0,151 |

Valori sotto 0,25 indicano **gruppi sfumati**, non confini netti: i cluster vanno letti come profili tipici, non come categorie separate. La PCA spiega il 34,6% e il 14,3% della varianza per le zone, il 29,8% e il 16,2% per i Comuni.

### 5.4 Risultati

**Zone OMI (k = 6, prezzi 2026-S1 rispetto a 2021-S1)**

| # | Etichetta | n | imputati | €/m² (mediana) | crescita %/anno | km ospedale | % frana P4 | % alluvione P3 |
|---|---|---|---|---|---|---|---|---|
| 1 | prezzi alti · in crescita · servizi vicini | 307 | 31 | 2.263 | +1,7 | 1,3 | 0,0 | 0,0 |
| 2 | prezzi alti · in crescita · servizi nella media · rischio alluvione | 75 | 17 | 2.175 | +1,8 | 2,6 | 0,0 | 24,6 |
| 3 | prezzi medi · in calo · servizi nella media | 306 | 42 | 900 | −1,3 | 4,4 | 0,3 | 0,0 |
| 4 | prezzi medi · servizi lontani | 494 | 208 | 875 | 0,0 | 8,0 | 0,0 | 0,0 |
| 5 | prezzi medi · servizi nella media · rischio frana | 58 | 20 | 750 | −0,9 | 8,1 | 0,7 | 0,0 |
| 6 | prezzi bassi · in calo · servizi nella media · sismicità alta + rischio frana | 267 | 188 | 435 | −5,1 | 7,1 | 7,3 | 0,0 |

**Comuni (k = 4)**

| # | Etichetta | n | €/m² | crescita %/anno | km ospedale | % frana P4 | % alluvione P3 |
|---|---|---|---|---|---|---|---|
| 1 | prezzi alti · servizi vicini | 100 | 1.213 | 0,0 | 1,9 | 0,3 | 0,0 |
| 2 | prezzi medi · servizi nella media · rischio alluvione | 31 | 875 | −1,0 | 8,0 | 0,1 | 16,8 |
| 3 | prezzi medi · servizi nella media | 156 | 758 | −1,0 | 9,5 | 0,3 | 0,0 |
| 4 | prezzi bassi · in calo · servizi nella media · sismicità alta | 86 | 433 | −5,0 | 7,3 | 11,8 | 0,4 |

**Nota:** il cluster 6 delle zone e il cluster 4 dei Comuni hanno molte unità con prezzo imputato (188 su 267 e 65 su 86). Il loro profilo di prezzo è quindi in parte stimato.

---

## 6. Previsione del prezzo al m²

### 6.1 Cosa si prevede

- **Serie:** il prezzo di compravendita delle **abitazioni civili in stato normale**, calcolato come media tra minimo e massimo OMI in €/m². Le righe con minimo o massimo uguale a 0 (non quotato) sono escluse.
- **Perché questa serie:** è la tipologia residenziale più diffusa, presente in **1.197 zone** con una quotazione nell'ultimo semestre, ed è confrontabile tra zone.
- **Orizzonti:** h = 1…10 semestri, cioè da 6 mesi a 5 anni, partendo dall'ultimo semestre osservato, il 2026-S1.

### 6.2 Variabile obiettivo

Si prevede la **variazione logaritmica** del prezzo, non il prezzo:

```
y(zona, o, h) = log p(zona, o + h) − log p(zona, o)
```

Perché il logaritmo:
- rende confrontabili zone da 300 e da 9.000 €/m²;
- trasforma le variazioni percentuali in differenze;
- permette di riportare la previsione in €/m² con `p̂ = p(T) · exp(ŷ)`.

### 6.3 Variabili usate (21 per ogni previsione)

Tutte le variabili sono misurate **all'origine o** della previsione, quindi senza informazioni dal futuro.

| Gruppo | Variabile | Definizione |
|---|---|---|
| Orizzonte | `h` | semestri di distanza (1–10) |
| Livello | `lvl` | log p(o) |
| Trend | `drift` | variazione logaritmica media per semestre, dal primo semestre disponibile fino a o |
| | `drift4` | (log p(o) − log p(o−4)) / 4: trend degli ultimi 2 anni; manca nel 7% delle righe, gestito nativamente dal modello |
| Geografia | `prov` | provincia (VT = 0, RI = 1, RM = 2, LT = 3, FR = 4) |
| | `fascia` | fascia OMI (B centrale = 0, C semicentrale, D periferica, E suburbana, R extraurbana = 4) |
| | `roma` | 1 se la zona è nel Comune di Roma |
| Rischi (della zona) | `pct_idro_P3`, `pct_idro_P1` | % della superficie a pericolosità idraulica elevata e bassa |
| | `pct_frana_P4`, `pct_frana_P3` | % della superficie a pericolosità da frana molto elevata ed elevata |
| | `sisma` | classe sismica più alta del Comune (1 = 5, 2A = 4, 2B = 3, 3A = 2, 3B = 1) |
| Servizi (della zona) | `lkm_ospedale`, `lkm_pronto_soccorso`, `lkm_farmacia`, `lkm_scuola`, `lkm_supermercato`, `lkm_stazione_treno`, `lkm_fermata_bus`, `lkm_ufficio_postale`, `lkm_universita` | log(1 + km) dal punto interno della zona al servizio più vicino |

**Variabile esclusa di proposito:** il **cluster**. È calcolato sui prezzi del 2026-S1, quindi usarlo per addestrare su origini precedenti introdurrebbe informazioni dal futuro (data leakage).

### 6.4 Costruzione del dataset di addestramento

- **Esempi:** per ogni origine o (dal 5° semestre, che serve per calcolare `drift4`) e ogni orizzonte h con o + h ≤ T, ogni zona dà un esempio (variabili all'origine o, obiettivo y). È un approccio diretto: un solo modello per tutti gli orizzonti, con h tra le variabili.
- **Dimensioni:** circa 42.000 esempi fino al 2023-S1 per il backtest; tutti gli esempi disponibili per il modello finale.

### 6.5 Modello

**Gradient boosting con regressione quantile**: `HistGradientBoostingRegressor` di scikit-learn 1.9, con `loss="quantile"`. Si addestra un modello per ogni quantile: **2,5%, 10%, 50%, 90% e 97,5%**.

| Iperparametro | Valore |
|---|---|
| `max_iter` | 300 |
| `learning_rate` | 0,05 |
| `max_depth` | 4 |
| `random_state` | 0 |

**Perché il gradient boosting**
- Cattura relazioni non lineari e interazioni, ad esempio fascia × provincia × trend, senza doverle specificare.
- Gestisce i valori mancanti nativamente.
- Con la perdita quantile dà direttamente i limiti degli intervalli.
- Su dati tabellari di queste dimensioni è il riferimento pratico.

**Perché le bande conformal (CQR)**
- I quantili del gradient boosting **sottostimano l'incertezza**: nel backtest la banda nominale all'80% conteneva solo il 57–72% dei prezzi reali.
- La Conformalized Quantile Regression (Romano et al., 2019) corregge le bande usando gli errori su un periodo di calibrazione tenuto da parte.

Procedura, con T l'ultimo semestre disponibile:

1. Si addestrano i modelli quantile sugli obiettivi con o + h ≤ T − 4.
2. Si calcolano i punteggi di non conformità sugli obiettivi con T − 4 < o + h ≤ T:
   `s = max(q_lo(x) − y, y − q_hi(x))`.
3. Per ogni orizzonte h e livello (80% con i quantili 10/90, 95% con 2,5/97,5):
   - con più di 50 punteggi per quell'h, la correzione Q è il quantile `livello · (1 + 1/n)` dei punteggi;
   - altrimenti si usano tutti i punteggi e si scala con √(h / h̄).
4. I modelli finali si addestrano su tutti i dati fino a T. Le bande sono `[q_lo − Q, q_hi + Q]`, sempre allargate quanto basta a contenere la mediana.

### 6.6 Dalla zona al Comune

- **Il prezzo del Comune** è la **mediana delle zone OMI** del Comune, semestre per semestre, sia per lo storico sia per ogni quantile previsto.
- **Quali zone entrano:** solo quelle con la **serie completa**, se sono almeno la metà delle zone del Comune; altrimenti tutte.
- **Perché:** nel 2017-S1 mancano dati per il 29% delle zone. Senza questa regola la mediana cambierebbe a causa del diverso insieme di zone, non dei prezzi; a Roma creava un picco artificiale nel 2017.

### 6.7 Scelta del modello: confronto

**Protocollo:** stima con i dati fino al 2023-S1 e verifica sui 6 semestri successivi, fino al 2026-S1, su 1.167 zone.

**Metriche:**
- **MAPE:** errore percentuale assoluto medio sul prezzo.
- **Copertura:** quota di prezzi reali dentro la banda all'80%.

| Modello | MAPE h = 1 / 2 / 3 / 4 / 5 / 6 (%) | Copertura 80% |
|---|---|---|
| Ingenuo: prezzo costante | 3,2 / 6,3 / 7,5 / 8,8 / 9,5 / 9,8 | 70–77% |
| Trend della zona | 3,5 … 10,5 | 76–83% |
| Trend gerarchico (zona → Comune → provincia) | 3,4 … 9,6 | 75–82% |
| Gradient boosting quantile | 3,3 … 7,6 | 57–72% |
| **Gradient boosting + CQR (scelto)** | **3,3 / 5,3 / 6,8 / 7,3 / 7,7 / 8,0** | **83–87%** |

La riga in grassetto è il risultato della pipeline definitiva. Il 7,6% a h = 6 della riga precedente veniva dall'esperimento di confronto, con una versione preliminare delle variabili.

**Risultato completo della pipeline definitiva:**

| h (semestri) | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| MAPE % | 3,3 | 5,3 | 6,8 | 7,3 | 7,7 | 8,0 |
| copertura banda 80% | 85,7 | 86,6 | 85,9 | 83,1 | 84,5 | 86,8 |
| copertura banda 95% | 97,5 | 90,1 | 94,5 | 97,0 | 99,2 | 99,7 |

**Come leggere il confronto**
- **A 6 mesi** nessun modello batte il prezzo costante, perché le quotazioni OMI cambiano raramente da un semestre all'altro.
- **Da 1 anno in su** il modello scelto riduce l'errore rispetto al prezzo costante: 8,0% contro 9,8% a 3 anni.
- **Le bande sono leggermente prudenti:** l'80% nominale copre l'83–87% dei prezzi reali.
- **Oltre i 3 anni (h = 7…10)** non esistono dati per verificare il modello: le previsioni ci sono, ma la pagina lo segnala come affidabilità non verificata.

### 6.8 Quanto conta ogni variabile

**Metodo:** permutation importance del modello mediano, addestrato fino al 2023-S1 e valutato su 24.682 esempi di verifica. Si misura di quanto peggiora l'errore assoluto medio della variazione logaritmica quando si mescolano i valori di una variabile, o di un intero blocco. L'analisi a blocchi è necessaria perché le variabili territoriali sono correlate tra loro e con la provincia.

| Blocco | Aumento dell'errore |
|---|---|
| Geografia (`prov`, `fascia`, `roma`) | **+38,5%** |
| Orizzonte `h` | **+9,0%** |
| Trend (`drift`, `drift4`) | +1,2% |
| Servizi (9 distanze) | 0,0% |
| Rischi (4 percentuali + sisma) | −0,2% |
| Livello del prezzo `lvl` | −1,0% |

Prese una per una, solo `prov` (+38%), `h` (+9%) e `drift4` (+1,7%) contano davvero.

**Interpretazione, da tenere presente quando si presentano i risultati**
- **Cosa coglie il modello:** soprattutto la **dinamica di mercato della provincia e della fascia** (ad esempio Frosinone in calo, Roma centrale stabile o in crescita), modulata dall'orizzonte e dal trend recente della zona.
- **Rischi e servizi:** entrano nel modello ma **non migliorano la previsione fuori campione**. Spiegano la differenza di *livello* tra le zone (si veda il clustering), non la differenza di *variazione* futura una volta nota la provincia. Inoltre sono statici, una sola fotografia, quindi non possono spiegare cambiamenti nel tempo.
- **Livello del prezzo:** permutarlo migliora leggermente l'errore. Il prezzo assoluto non aiuta a prevedere la variazione, e il modello potrebbe essere semplificato.
- **Conseguenza pratica:** non si deve affermare che una zona scende "per il rischio frana" o "per i servizi lontani". Il modello non fornisce questa evidenza: la causa più difendibile è "la zona segue il trend della sua provincia e della sua fascia".

### 6.9 Output

`webapp/data/previsioni.json` contiene:
- `semestri` e `futuri`: le etichette dei semestri osservati e previsti;
- `backtest`;
- `zone[k]` per zona OMI (`"catasto|zona"`) e `comuni[catasto]` per Comune. Ognuno ha:
  - `s`: lo storico in €/m²;
  - `f`: per h = 1…10 la quintupla `[mediana, lo80, hi80, lo95, hi95]`;
  - `n` (solo Comuni): il numero di zone usate per la mediana.

**Distribuzione delle previsioni a 3 anni sulle zone:**
- mediana −1,1%, intervallo da −27,1% a +6,2%;
- 52% delle zone in calo oltre l'1%;
- 21% in crescita oltre l'1%.

---

## 7. Web app

- **Tecnologia:** HTML, CSS e JavaScript senza framework; mappa Leaflet 1.9.4 con rendering canvas. Va servita via HTTP, ad esempio con `python3 -m http.server 8765 -d webapp`, non aperta come `file://`.
- **Layout:**
  - **Sidebar:** modalità, misura, orizzonte, filtri, legenda e layer.
  - **Mappa:** al centro.
  - **Pannello destro:** indicatori, scheda di dettaglio e classifica.
  - **Assistente:** pulsante tondo in basso a destra della mappa; apre una finestra di chat sopra la mappa (sezione 8). Al primo accesso ha un'etichetta "Chiedi all'assistente" e un anello pulsante, che spariscono dopo la prima apertura (ricordata in `localStorage`). Il badge "AI" diventa grigio se il server o la chiave mancano.
- **Stile:** IBM Plex Sans e Mono; neutri graphite, accento cobalto `#1757ac`; tema chiaro di default, con tema scuro e automatico disponibili.
- **Modalità della mappa:**
  - **Quotazioni OMI (zone):** vendita, affitto, rendimento lordo, variazione rispetto a un semestre base, previsione (variazione % a 1–5 anni, scala divergente con soglie ±1, ±5, ±10%).
  - **Indicatori territoriali (Comuni):** uno dei 63 indicatori.
  - **Cluster:** delle zone OMI (k = 6); un clic sulla legenda isola un cluster.
  - **Solo layer.**
- **Classi di colore:** quintili delle unità filtrate, o di quelle visibili con "Adatta i colori alla vista".
- **Layer sovrapponibili:** confini comunali, 3 classi idrauliche, 5 classi di frana, 18 categorie di servizi.
- **Scheda previsione**, per zona, Comune e anche in modalità cluster:
  - prezzo di oggi e previsto, con variazione e banda all'80%;
  - grafico con storico, mediana tratteggiata e bande all'80% e 95%, con mirino e tooltip (navigabile con le frecce da tastiera);
  - orizzonte da 1 a 5 anni;
  - nota con l'errore del backtest, oppure l'avviso oltre i 3 anni.
- **Codice:**
  - `app.js`: stato, zone OMI, legenda, grafico storico, controlli;
  - `territorio.js`: Comuni, indicatori, layer;
  - `cluster.js`: cluster;
  - `previsioni.js`: previsione;
  - `chat.js`: assistente (pulsante, finestra, invio delle domande, azioni sulla mappa).
- **Cache del browser:** gli asset hanno un parametro di versione (`?v=N`); va incrementato a ogni modifica.

---

## 8. Assistente LLM

### 8.1 Cosa fa

Risponde in italiano a domande su prezzi, previsioni, rischi, servizi e cluster, ad esempio *"Comuni in provincia di Viterbo sotto 900 €/m² con ospedale entro 10 km"*. L'LLM **non risponde a memoria**: decide quali tool chiamare, i tool leggono i dati del progetto, e la risposta deve usare solo i numeri restituiti. Può anche muovere la mappa: inquadra Comuni o zone, li evidenzia e accende i layer di servizi o rischi pertinenti.

### 8.2 Architettura

| File | Ruolo |
|---|---|
| `server/app.py` | server HTTP della libreria standard (`ThreadingHTTPServer`): file statici di `webapp/` più `GET /api/status` e `POST /api/chat`; contiene il prompt di sistema e il ciclo LLM ↔ tool |
| `server/llm.py` | client per l'API `/chat/completions` compatibile OpenAI, con tool calling; solo `urllib` |
| `server/tools.py` | i 13 tool, i loro schemi JSON e il caricamento dei dati |
| `server/ask.py` | prova da terminale, senza browser (`make llm-test Q="…"`) |
| `server/report.py`, `server/report_template.tex` | report PDF della conversazione (sezione 8.7) |
| `webapp/chat.js` | interfaccia: pulsante, finestra, rendering del markdown (grassetto, elenchi, tabelle; nessun HTML dal modello), applicazione delle azioni sulla mappa |

**Ciclo di una domanda**
1. Il browser invia la cronologia della conversazione (`{"messages": [...]}`) a `/api/chat`.
2. Il server aggiunge il prompt di sistema e chiama l'LLM con gli schemi dei tool.
3. Se l'LLM chiede dei tool, il server li esegue e gli restituisce il risultato in JSON compatto (troncato a 14.000 caratteri). Si ripete fino a una risposta testuale, al massimo **8 passi**.
4. La risposta contiene `reply` (testo), `actions` (azioni sulla mappa), `tools` (tool chiamati con argomenti e fonte), `usage` (token) e `model`.

La chiave API resta sul server: il browser parla solo con `/api/chat`.

### 8.3 Tool

| Tool | Cosa restituisce | Fonte |
|---|---|---|
| `trova_comune` | Comuni corrispondenti a un nome, anche parziale, con codice catastale e provincia | OSM, OMI |
| `prezzi_comune` | quotazioni di vendita e affitto (min–max) per tutte le zone di un Comune, con la mediana comunale; per tipologia e semestre | OMI |
| `storico_prezzi` | serie semestrale del prezzo di un Comune (mediana delle zone) o di una zona OMI | OMI |
| `classifica_prezzi` | classifica di Comuni o zone per vendita, affitto, rendimento lordo o variazione negli ultimi N anni, con filtro per provincia | OMI |
| `rischi_comune` | zona sismica, % di superficie e distanze per le classi idrauliche e di frana | Regione Lazio, ISPRA |
| `classifica_rischio` | classifica dei Comuni per rischio frana, alluvione o sismicità | ISPRA, Regione Lazio |
| `servizi_comune` | numero e distanza del più vicino per le 18 categorie; con una categoria, anche l'elenco con i nomi | OSM |
| `servizi_vicini` | i servizi di una categoria più vicini a un Comune (dal municipio) o a un punto lat/lon, con distanza | OSM |
| `cerca_comuni` | ricerca multicriterio: fascia di prezzo, provincia, sismicità massima, % massima di frana o alluvione, distanza massima da ospedale, pronto soccorso, scuola, stazione, supermercato, farmacia | OMI, OSM, ISPRA, Regione Lazio |
| `cluster` | i 6 cluster delle zone: tutti, uno per `id`, oppure quelli a cui appartengono le zone di un Comune | `cluster_zone.json` |
| `previsione_prezzi` | previsione di un Comune o di una zona a 1–5 anni, con bande 80% e 95% | `previsioni.json` |
| `classifica_previsioni` | Comuni o zone con la crescita o il calo previsti maggiori | `previsioni.json` |
| `mostra_sulla_mappa` | non legge dati: registra le azioni sulla mappa (evidenziare e inquadrare Comuni o zone, accendere layer di servizi o rischi, cambiare modalità) | — |

I dati sono gli stessi della web app: `omi.sqlite`, i CSV degli indicatori di `dataset/derived/`, i servizi OSM assegnati ai Comuni, `cluster_zone.json` e `previsioni.json`.

### 8.4 Prompt di sistema (regole principali)

- Rispondere in italiano, in modo breve.
- Ogni numero deve venire da un tool chiamato nella conversazione; se il dato non c'è, dirlo.
- Citare la fonte, ad esempio "(fonte: OMI 2026 S1)".
- Ricordare che le quotazioni OMI sono intervalli, non prezzi di transazione.
- Per i luoghi citati, chiamare `mostra_sulla_mappa`.
- Per le previsioni riportare sempre la banda all'80% e dire che sono stime del modello.

### 8.5 Modelli e configurazione

La configurazione è in `llm.env` nella cartella del progetto (modello in `llm.env.example`; `make serve` lo crea al primo avvio). Le variabili d'ambiente hanno la precedenza.

| Variabile | DeepSeek | LLM locale |
|---|---|---|
| `LLM_PROVIDER` | `deepseek` (default se c'è la chiave) | `local` |
| `LLM_BASE_URL` | `https://api.deepseek.com/v1` | `http://localhost:11434/v1` (Ollama) |
| `LLM_MODEL` | `deepseek-flash` (V4.1-Flash; in alternativa `deepseek-v4-pro`) | `qwen2.5:7b-instruct` |
| chiave | `DEEPSEEK_API_KEY` | `LLM_API_KEY`, se il server la richiede |

In locale va bene qualunque server con API compatibile OpenAI e supporto ai tool: Ollama, llama.cpp (`llama-server --jinja`), vLLM, LM Studio. Serve un modello addestrato al tool calling.

**`llm.env` non va mai committato:** contiene la chiave ed è escluso da `.gitignore` (`llm.env`, `*.env`).

### 8.6 Tracciabilità e costi

Ogni domanda è registrata in `logs/assistente.jsonl` (escluso da git) con data e ora, domanda, risposta, modello, tool chiamati con argomenti, fonti ed esito, eventuali errori, secondi e token: input, output, input in cache e non in cache (campi `prompt_cache_hit_tokens` e `prompt_cache_miss_tokens` restituiti da DeepSeek) e numero di chiamate all'LLM. Così si può verificare da quali dati viene ogni risposta. Nell'interfaccia, sotto ogni risposta, "N ricerche nei dati" elenca i tool usati, con modello, secondi e token.

Con DeepSeek una domanda tipica usa circa **15.000 token**, quasi tutti di input. La stima dei costi è nella sezione 9.

### 8.7 Report della conversazione

Il pulsante **Report** nell'intestazione della chat (attivo dopo la prima risposta) scarica un PDF con:
- intestazione: data, modello, numero di domande, ricerche e token;
- **sintesi delle ricerche**: per ogni tool chiamato, i parametri usati (i termini di ricerca) e una frase su cosa ha trovato;
- per ogni domanda: le ricerche con fonte, la risposta dell'assistente (con elenchi e tabelle) e modello, tempo e token;
- l'elenco delle fonti interrogate e le note di metodo.

**Come funziona**
- La frase "cosa è stato trovato" è calcolata dal server sul risultato vero del tool (`report.esito`, campo `esito` di ogni tool nella risposta di `/api/chat` e nel log), non scritta dall'LLM.
- Il browser tiene in memoria i turni della conversazione e li manda a `POST /api/report` **solo al clic**. Il server riempie `server/report_template.tex` (segnaposto `<<NOME>>`, testo già escapato per LaTeX) e lo compila con `pdflatex` in due passate, in una cartella temporanea e senza shell escape. Ci vuole circa un secondo.
- Se `pdflatex` non c'è, si scarica il sorgente `.tex`. Con `"formato": "tex"` si ottiene sempre il sorgente.
- Il template si può modificare (stile, testi, colonne) lasciando i segnaposto. Usa IBM Plex e i colori del sito; servono i pacchetti `plex-sans`, `plex-mono`, `tcolorbox`, `booktabs`, `longtable`, `tabularx`, `lastpage`, `fancyhdr`, inclusi in TeX Live.
- I caratteri che pdflatex non sa comporre (emoji, alfabeti non latini) vengono tolti dal testo.

---

## 9. Costi operativi e scelte di architettura

Questa sezione risponde al vincolo 4 della traccia: giustificare l'architettura e stimare costi operativi, consumo di token, latenza e colli di bottiglia per **10.000 interrogazioni al giorno**.

Il sistema ha due parti con costi molto diversi:

| Parte | Quando gira | Costo |
|---|---|---|
| **Dati derivati**: quotazioni, indicatori, cluster, previsioni | offline, una volta ogni aggiornamento delle fonti | qualche minuto di CPU; non dipende dal numero di utenti |
| **Assistente LLM** | a ogni domanda | token pagati a DeepSeek; cresce con il numero di domande |

La mappa, le schede, i cluster e le previsioni sono file JSON statici: servirli costa come servire una pagina web, anche con 10.000 utenti.

### 9.1 Dati derivati: come si calcolano e quanto costano

Ogni dato mostrato dal sito è calcolato prima, negli script della pipeline (sezione 3), e salvato in `webapp/data/` o in `dataset/derived/`. Il sito e l'assistente leggono solo questi file.

| Passo | Come si calcola | Output | Tempo (reale) | CPU | Quando si rifà |
|---|---|---|---|---|---|
| Quotazioni (`webapp/build_data.py`) | legge `omi.sqlite`; per ogni zona, tipologia, stato e semestre scrive minimo e massimo; marca lo stato prevalente; semplifica i perimetri (Douglas-Peucker, 4 m) | `omi.json` 5,3 MB, `zones.geojson` 8,8 MB | 2,9 s | 2,7 s | ogni semestre OMI |
| Estrazione OSM (`scripts/extract_osm_lazio.py`) | una passata sul file `.pbf` dell'Italia (2,2 GB) con osmium: ricostruisce i poligoni dei confini comunali (`admin_level=8`) e prende i servizi delle 18 categorie in un riquadro con 20 km di margine; le aree diventano il loro centroide | confini 4,2 MB, servizi 2,8 MB (CSV) | 104,5 s | 171 s | quando si aggiorna l'estratto OSM |
| Indicatori territoriali (`scripts/build_territorio.py`) | in UTM 33N (EPSG:32633): intersezione dei poligoni ISPRA con Comuni e zone (% di superficie, numero di aree), distanza dal punto di riferimento all'area o al servizio più vicino (indice spaziale STRtree), conteggio dei servizi; unione con la classificazione sismica per codice ISTAT; semplificazione dei layer a 12 m | `territorio.json` 0,5 MB, `layers/` 18 MB, 2 CSV di indicatori | 118,9 s | 121 s | quando cambiano ISPRA, OSM o la classificazione sismica |
| Clustering (`scripts/cluster_territorio.py`) | 19 variabili in 3 blocchi, winsorizzazione, z-score, pesi per blocco, K-means con k = 6 (sezione 5) | `cluster_zone.json` 0,2 MB | 1,3 s | 11 s | dopo quotazioni o indicatori |
| Previsioni (`pipeline/build_previsioni.py`) | circa 42.000 esempi; 5 modelli di gradient boosting quantile più calibrazione conformal; previsione di tutte le zone e mediana per Comune (sezione 6) | `previsioni.json` 0,5 MB | 33,2 s | 612 s (multi-thread) | ogni semestre OMI |
| Caricamento dei dati nel server dell'assistente | legge CSV, confini e servizi in memoria e costruisce gli indici | — | 1,1 s | 4 s | a ogni avvio del server |

Misure del 3/12/2026 su un portatile con Intel Core i7-14700HX (28 thread) e 32 GB di RAM.

- **Totale:** circa **4,5 minuti** di tempo reale per rifare tutto, di cui quasi 4 per OSM e indicatori territoriali.
- **Memoria:** il picco è l'estrazione OSM, con circa **8,4 GB**, perché ricostruisce i poligoni dei confini dall'Italia intera. Con l'estratto `centro-*.osm.pbf` (371 MB) basta molta meno memoria. Gli altri passi stanno sotto questo picco.
- **Escluso:** il download OMI (`make omi`), che dipende dal limite di richieste del servizio GEOPOI e dura ore. Si fa una volta e poi riprende solo i semestri nuovi.
- **Frequenza:** le quotazioni OMI escono ogni 6 mesi, quindi l'intera pipeline gira **2 volte l'anno**: meno di 10 minuti di CPU all'anno, costo praticamente nullo.
- **Determinismo:** rieseguendo la pipeline con gli stessi dati, `cluster_zone.json` e `previsioni.json` sono identici al byte; in `omi.json` e `territorio.json` cambia solo la data di generazione.

**Il modello di previsione non pesa sui costi di esercizio:**
- si allena offline, in circa 33 secondi, solo quando arrivano nuovi dati OMI;
- le previsioni sono già calcolate in `previsioni.json`, e rispondere a una richiesta è una lettura da file, quindi il costo è zero con 10 o con 10.000 richieste;
- il suo unico costo in token sono le poche centinaia di token del risultato che l'LLM legge quando chiama `previsione_prezzi`, già compresi nella stima della sezione 9.2.

Lo stesso vale per il clustering. Il report PDF (sezione 8.7) costa circa 1 secondo di CPU ed è generato solo quando l'utente lo chiede.

### 9.2 Assistente: consumo di token

Misurato sulle 8 domande vere fatte a DeepSeek il 3/12/2026, registrate in `logs/assistente.jsonl`:

| Domanda | Ricerche | Token input | Token output | Secondi |
|---|---|---|---|---|
| senza ricerche (es. "cosa puoi fare") | 0 | 3.348 | 472 | 3,1 |
| con 1 ricerca | 1 | 8.481 | 452 | 3,6 |
| tipica, con 2–3 ricerche | 2–3 | 14.500–17.500 | 580–1.090 | 4,6–8,3 |
| **mediana** | **2** | **14.785** | **660** | **5,2** |

**Perché l'input pesa 20 volte l'output**
- Ogni chiamata all'LLM rimanda il prompt di sistema e gli schemi dei 13 tool, circa 3.300 token in tutto.
- Ogni ricerca aggiunge una chiamata, che rimanda tutto il contesto più il risultato appena ottenuto. Una domanda con 2 ricerche fa 3 chiamate.

Per 10.000 domande al giorno, con i valori mediani: **147,8 milioni di token di input** e **6,6 milioni di token di output** al giorno.

### 9.3 Assistente: costo con DeepSeek

**Prezzi** in $ per milione di token, dalla pagina ufficiale (<https://api-docs.deepseek.com/quick_start/pricing>, letta il 3/12/2026):

| Modello | Input in cache | Input non in cache | Output |
|---|---|---|---|
| `deepseek-flash` (V4.1-Flash), fuori punta | 0,003 | 0,15 | 0,60 |
| `deepseek-flash`, in punta | 0,006 | 0,30 | 1,20 |
| `deepseek-v4-pro`, fuori punta | 0,022 | 0,66 | 1,98 |
| `deepseek-v4-pro`, in punta | 0,044 | 1,32 | 3,96 |

- **Ore di punta:** 01–04 e 06–10 UTC, dal lunedì al venerdì; costano il doppio. In Italia la fascia 06–10 UTC è la mattina (7–11 d'inverno, 8–12 d'estate), quando gli utenti sono attivi. Si ipotizza quindi il **30% del traffico in punta**.
- **Cache:** DeepSeek mette in cache automaticamente la parte iniziale di una richiesta già vista: prompt di sistema e tool sempre, e dentro la stessa domanda il contesto delle chiamate precedenti. Si stima il **75% dell'input in cache**. La prima domanda misurata con `deepseek-flash` (3 chiamate, 11.989 token di input) ne ha avuti in cache 7.552, cioè il **63%**: con questo valore lo scenario di riferimento sale a circa **15 $ al giorno e 457 $ al mese**. Una sola domanda non basta: `make costi` usa da solo la percentuale misurata su tutte le domande nuove del log.
- **Modello:** il progetto usa `deepseek-flash` (V4.1-Flash), il default in `server/llm.py`. Le 8 domande misurate in 9.2 sono state fatte con il vecchio nome `deepseek-chat`, ormai assente dal listino.

**Costo per 10.000 domande al giorno** (`make costi`, 30 giorni al mese):

| Scenario | $ al giorno | $ al mese | Cent per domanda |
|---|---|---|---|
| **Flash, 75% in cache, 30% in punta (scenario di riferimento)** | **12,8** | **384** | **0,13** |
| Flash, senza cache, 30% in punta (pessimista) | 34,0 | 1.019 | 0,34 |
| Flash, 75% in cache, tutto fuori punta (ottimista) | 9,8 | 295 | 0,10 |
| V4-Pro, 75% in cache, 30% in punta | 51,9 | 1.556 | 0,52 |
| V4-Pro, senza cache, 30% in punta | 143,8 | 4.315 | 1,44 |

Nello scenario di riferimento il costo si divide circa così: 55% input non in cache, 40% output, meno del 5% input in cache. Su un anno sono circa **4.700 $** con Flash.

**Alternativa locale.** Con un LLM open-weights servito in casa (ad esempio Qwen2.5 7B con Ollama o vLLM) non si pagano token, ma servono una o più GPU dedicate. I modelli piccoli sbagliano più spesso la scelta dei tool. Ha senso se i dati non devono uscire dall'ente. Per 10.000 domande al giorno, i circa 384 $ al mese di DeepSeek Flash sono dello stesso ordine del noleggio di una sola GPU, senza doverla gestire. Il modello locale non è stato misurato nel progetto: il confronto va fatto con le stesse domande e `make llm-test`.

### 9.4 Latenza e colli di bottiglia

- **Latenza:** mediana 5,2 secondi per domanda, massimo 8,3. Quasi tutta è attesa dell'LLM: i tool rispondono in millisecondi perché i dati sono in memoria. Ogni ricerca aggiunge una chiamata, circa 1,5–2 secondi.
- **Carico:** 10.000 domande al giorno sono in media 0,12 al secondo. Con un picco 10 volte la media, circa 1,2 domande al secondo, ci sono circa 7 domande in corso contemporaneamente. Il limite di concorrenza di DeepSeek Flash è 2.500, e il server multi-thread regge senza problemi; per più istanze basta replicare il server, che non ha stato.
- **Collo di bottiglia 1, token di input:** prompt e schemi dei tool sono rimandati a ogni chiamata. Si riducono accorciando le descrizioni dei tool, restituendo risultati più compatti (oggi troncati a 14.000 caratteri) e sfruttando la cache, mettendo prima le parti fisse e poi quelle variabili.
- **Collo di bottiglia 2, numero di chiamate:** ogni ricerca è un giro in più con l'LLM, quindi più costo e più latenza. Il tool `cerca_comuni`, che combina più criteri in una sola chiamata, va in questa direzione.
- **Collo di bottiglia 3, dipendenza dal fornitore:** prezzi e nomi dei modelli cambiano (DeepSeek ha già ritirato dei nomi di modello). La configurazione in `llm.env` permette di cambiare fornitore o passare a un modello locale senza toccare il codice.

### 9.5 Perché questa architettura

| Scelta | Alternativa scartata | Motivo |
|---|---|---|
| Dati pre-calcolati in JSON statici | database e API per ogni richiesta | i dati cambiano 2 volte l'anno: calcolarli prima costa minuti all'anno e rende la mappa veloce e gratuita da servire |
| LLM con tool che leggono i dati del progetto | LLM che risponde a memoria, o RAG su documenti | ogni numero viene da una funzione deterministica sui dati sorgente e la risposta è tracciabile (vincolo 2); i dati sono tabellari, quindi una funzione è più precisa di una ricerca testuale |
| API compatibile OpenAI, fornitore configurabile | SDK legato a un solo fornitore | lo stesso codice funziona con DeepSeek e con modelli locali (Ollama, vLLM, llama.cpp) |
| DeepSeek Flash | modelli più grandi, come V4-Pro | il compito è scegliere i tool e riassumere risultati già calcolati, che non richiede un modello grande; costa circa 4 volte meno di V4-Pro |
| Server Python con la sola libreria standard | framework web | un solo endpoint; nessuna dipendenza in più; la chiave API resta sul server |
| Gradient boosting quantile più CQR, offline | modelli di serie storiche o reti neurali | dati tabellari e storia breve; bande di incertezza calibrate; addestramento in 33 secondi (sezione 6) |

---

## 10. Limiti noti

1. **Le quotazioni OMI non sono prezzi di transazione.** Sono intervalli stimati dall'Agenzia delle Entrate e cambiano di rado: il 53% delle variazioni semestrali è zero. Per questo le previsioni crescono o scendono a gradini e il modello fatica a battere il prezzo costante a 6 mesi.
2. **Storia breve:** 19 semestri. Gli orizzonti di 4 e 5 anni non sono verificabili.
3. **Variabili territoriali statiche:** valgono per una sola data e non spiegano le variazioni future (sezione 6.8).
4. **Mediana comunale dei quantili:** la mediana delle bande delle zone non è esattamente la banda della mediana del Comune; è un'approssimazione.
5. **Codifica ordinale della provincia:** per un modello ad alberi è accettabile, ma l'ordine VT–RI–RM–LT–FR è arbitrario.
6. **Clustering:** silhouette bassa (0,18–0,20), quindi gruppi sfumati. Molte unità del cluster dei prezzi bassi hanno prezzi imputati. La crescita usata nel clustering copre 2021–2026, quindi il clustering descrive il presente e non va usato come variabile di previsione.
7. **OSM:** la completezza dei servizi varia per zona. Le distanze sono in linea d'aria, non su strada.
8. **Previsioni sulle sole abitazioni civili in stato normale.** Le altre tipologie (ville, uffici, negozi) non sono previste.
9. **Assistente LLM:**
   - può scegliere il tool sbagliato o interpretare male una domanda ambigua; i numeri vengono dai tool, ma il testo intorno è generato e va controllato con l'elenco "ricerche nei dati";
   - con DeepSeek le domande e i risultati dei tool escono verso un servizio esterno; con un LLM locale restano sulla macchina, ma i modelli piccoli (7B) sbagliano più spesso i tool;
   - non ha memoria tra sessioni: la cronologia vive nella pagina e si perde ricaricandola (scaricare il report prima di ricaricare);
   - il server è pensato per uso locale o in rete interna (`make serve-public`): non ha autenticazione né limiti di richieste.

---

## 11. Componenti provati e rimossi

Nel corso del lavoro sono stati sviluppati e poi tolti questi componenti. Le fonti elencate qui **non sono usate** dalla versione attuale.

| Componente | Fonti | Perché è stato rimosso |
|---|---|---|
| Seconda interfaccia React + TypeScript (Vite, MapLibre) con backend FastAPI | ISTAT (confini comunali 2025), ISPRA IdroGEO (indicatori di rischio per Comune), PM10 2024 per stazione, OSM (ospedali, scuole, sottostazioni, aree industriali, fotovoltaico) | si è scelto di avere una sola interfaccia, la web app statica |
| Sezione energia | GME (prezzi zonali Centro-Sud e PUN), ARERA e Portale Offerte (offerte PLACET e mercato libero) | faceva parte dell'interfaccia rimossa |
| Serie storiche del gas | MASE (consumi di gas per settore), ARERA (prezzi storici) | giudicate non necessarie |
| Serie storiche di frane e alluvioni | ISPRA IFFI | non usate |
| Commento sul perché della previsione | DeepSeek V4.1 Flash via OpenRouter, generato offline sui soli dati della scheda | rimosso su richiesta; la sezione 6.8 mostra anche che attribuire il calo a rischi o servizi non sarebbe supportato dal modello |
| Modello di previsione provvisorio | prezzo del semestre × 1,09 | sostituito dal modello della sezione 6 |
| Cluster dei Comuni nella mappa (`cluster_comuni.json`) | stesse fonti del clustering | si è tenuto solo il clustering delle zone con k = 6, più dettagliato e con silhouette più alta |
| Assistente come scheda del pannello destro | — | sostituito dal pulsante tondo sulla mappa, per non togliere spazio a dettaglio e classifica |

Le versioni precedenti sono recuperabili dalla storia git del ramo `webapp-previsioni`.

---

## 12. Riprodurre i risultati

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make omi                 # download OMI (lungo, riprendibile) -> dataset/omi_lazio/omi.sqlite
make data                # omi.json, territorio, cluster, previsioni
make serve               # sito + assistente su http://127.0.0.1:8765 (crea llm.env al primo avvio)
make serve-static        # solo il sito, senza assistente
make llm-test Q="Quanto costa una casa a Frascati?"   # prova l'assistente da terminale
make costi               # stima dei costi per 10.000 domande/giorno dal log (N=... per un altro volume)
```

Per l'assistente: mettere `DEEPSEEK_API_KEY` in `llm.env`, oppure `LLM_PROVIDER=local` con un server locale avviato (ad esempio `ollama serve` e `ollama pull qwen2.5:7b-instruct`).

**File da scaricare a mano in `dataset/`:**
- `italy-*.osm.pbf` (o `centro-*.osm.pbf`) da Geofabrik;
- la cartella `Mosaicatura_ISPRA_2020_aree_pericolosita_idraulica/` con gli shapefile `HPH_*`, `MPH_*` e `LPH_*`;
- `Mosaicatura_ISPRA_2024_pericolosita_frana_PAI/…gdb`;
- `classificazione_sismica_lazio_2025.csv`.

**Determinismo:** con gli stessi dati in ingresso, il clustering e la previsione sono deterministici (`random_state = 0`). Rilanciando `make previsioni` si ottiene un `previsioni.json` identico.

**Per il report PDF:** una distribuzione LaTeX con `pdflatex` (ad esempio TeX Live).

**Dipendenze principali:** numpy, pandas, geopandas, pyogrio, shapely, pyproj, osmium, scikit-learn 1.9. Il server dell'assistente usa la libreria standard per HTTP e chiamate all'LLM, più numpy, pandas e shapely (già richiesti) per i dati.
