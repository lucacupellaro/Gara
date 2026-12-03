# Lazio · prezzi delle case, rischio e territorio

Web app statica (HTML, CSS, JavaScript e Leaflet) che mostra sulla mappa del Lazio:

- le quotazioni immobiliari OMI per zona: vendita, affitto, rendimento e variazioni;
- gli indicatori territoriali per Comune: pericolosità idraulica e da frana (ISPRA), zona sismica, distanza dai servizi (OpenStreetMap);
- i cluster di zone e Comuni costruiti su prezzi, rischi e servizi;
- la previsione del prezzo al m² a 1–5 anni con bande di confidenza, con un breve commento sul perché sale o scende.

## Avvio

```bash
make serve            # prepara i dati mancanti e apre il sito su http://127.0.0.1:8765
# oppure, con i dati già presenti in webapp/data:
python3 -m http.server 8765 -d webapp
```

`make help` elenca tutti i comandi.

## Struttura

| Percorso | Contenuto |
|---|---|
| `webapp/` | la web app: `index.html`, `style.css`, `app.js` (zone OMI), `territorio.js` (rischi, servizi, Comuni), `cluster.js`, `previsioni.js` |
| `webapp/data/` | i dati già pronti letti dalla pagina |
| `webapp/build_data.py` | esporta le quotazioni OMI in `omi.json` e `zones.geojson` |
| `scripts/` | download OMI, estrazione OSM, indicatori territoriali, clustering |
| `pipeline/build_previsioni.py` | modello di previsione → `webapp/data/previsioni.json` |
| `pipeline/build_commenti.py` | commenti DeepSeek sul perché della previsione → `webapp/data/commenti.json` |

## Previsione del prezzo al m²

- **Cosa prevede:** abitazioni civili in stato normale, valore medio tra minimo e massimo OMI.
- **Modello:** gradient boosting con regressione quantile sulla variazione logaritmica del prezzo a h semestri. Le bande all'80% e al 95% sono calibrate con il metodo conformal (CQR).
- **Variabili:** prezzo attuale, andamento recente e di lungo periodo, orizzonte, fascia, provincia, rischi naturali, zona sismica e distanze dai servizi.
- **Backtest:** stima fino al 1° semestre 2023, verifica sui semestri successivi. Errore medio del 3,3% a 6 mesi, del 5,3% a 1 anno e dell'8,0% a 3 anni; la banda all'80% contiene l'83–87% dei prezzi reali.
- **Oltre i 3 anni:** l'affidabilità non è verificabile con la storia disponibile, che parte dal 2017, e la pagina lo segnala.

```bash
make previsioni       # circa 30 secondi
```

## Commento sul perché

- **Come nasce:** `pipeline/build_commenti.py` chiede a DeepSeek (`deepseek/deepseek-v4.1-flash` via OpenRouter) 2–3 frasi per ogni zona e Comune.
- **Cosa vede il modello:** solo i dati della scheda, cioè andamento storico, previsione con le bande, rischi e servizi confrontati con la mediana del Lazio. Ha l'istruzione di non inventare cause esterne.
- **Perché sono pre-generati:** la pagina è statica e la chiave non deve stare nel browser, quindi i testi vengono salvati in `webapp/data/commenti.json`.
- **Rilancio:** rigenera solo le voci i cui dati sono cambiati. Tutte le 1.570 voci costano meno di 1 $.

```bash
echo "OPENROUTER_API_KEY=..." > .env   # file escluso da git
make commenti
```

## Fonti

Agenzia delle Entrate – OMI (CC BY 4.0) · ISPRA, mosaicature della pericolosità idraulica 2020 e da frana PAI 2024 · Regione Lazio, classificazione sismica 2025 · © OpenStreetMap contributors (ODbL) · mappa di base © Esri.
