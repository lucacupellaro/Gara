# Lazio · prezzi delle case, rischio e territorio

Web app statica (HTML, CSS, JavaScript e Leaflet) che mostra sulla mappa del Lazio:

- le quotazioni immobiliari OMI per zona: vendita, affitto, rendimento e variazioni;
- gli indicatori territoriali per Comune: pericolosità idraulica e da frana (ISPRA), zona sismica, distanza dai servizi (OpenStreetMap);
- i cluster di zone e Comuni costruiti su prezzi, rischi e servizi;
- la previsione del prezzo al m² a 1–5 anni con bande di confidenza.

La documentazione tecnica completa (fonti, dataset, clustering, modello di previsione, validazione e limiti) è in [`docs/DOCUMENTAZIONE_TECNICA.md`](docs/DOCUMENTAZIONE_TECNICA.md).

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

## Previsione del prezzo al m²

- **Cosa prevede:** abitazioni civili in stato normale, valore medio tra minimo e massimo OMI.
- **Modello:** gradient boosting con regressione quantile sulla variazione logaritmica del prezzo a h semestri. Le bande all'80% e al 95% sono calibrate con il metodo conformal (CQR).
- **Variabili:** prezzo attuale, andamento recente e di lungo periodo, orizzonte, fascia, provincia, rischi naturali, zona sismica e distanze dai servizi.
- **Backtest:** stima fino al 1° semestre 2023, verifica sui semestri successivi. Errore medio del 3,3% a 6 mesi, del 5,3% a 1 anno e dell'8,0% a 3 anni; la banda all'80% contiene l'83–87% dei prezzi reali.
- **Oltre i 3 anni:** l'affidabilità non è verificabile con la storia disponibile, che parte dal 2017, e la pagina lo segnala.

```bash
make previsioni       # circa 30 secondi
```

## Assistente (LLM)

Pulsante tondo in basso a destra della mappa: apre una chat per domande in linguaggio naturale su prezzi, previsioni, rischi e servizi.
L'LLM non risponde a memoria: chiama 13 tool che interrogano i dati del progetto (`server/tools.py`) e può muovere
la mappa (inquadrare comuni o zone, accendere i layer di servizi e rischi).

- **Server:** `server/app.py` serve il sito e l'API `/api/chat`; la chiave resta sul server.
- **Modello:** DeepSeek (`deepseek-flash`) oppure un LLM locale con API compatibile OpenAI (Ollama, llama.cpp, vLLM). Configurazione in `llm.env` (modello in `llm.env.example`).
- **Report:** il pulsante *Report* nella chat scarica un PDF (LaTeX, `server/report_template.tex`) con domande, termini di ricerca, cosa è stato trovato e fonti; serve `pdflatex`.
- **Grounding e costi:** ogni domanda è registrata in `logs/assistente.jsonl` con tool, argomenti, fonti e token.

```bash
make serve                                   # crea llm.env al primo avvio
make llm-test Q="Comuni sotto 900 €/m² con ospedale entro 10 km"
```

## Fonti

Agenzia delle Entrate – OMI (CC BY 4.0) · ISPRA, mosaicature della pericolosità idraulica 2020 e da frana PAI 2024 · Regione Lazio, classificazione sismica 2025 · © OpenStreetMap contributors (ODbL) · mappa di base © Esri.
