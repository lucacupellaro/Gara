# OMI Lazio – pipeline dati e web app
#
#   make            = make all: prepara tutti i dati della web app (salta i passi gia' aggiornati)
#   make serve      = avvia il sito su http://localhost:8765
#   make help       = elenco dei comandi
#
# I passi si rieseguono solo se cambiano i loro input (script o dati sorgente).
# Il download OMI e' lungo e non parte da solo: usa "make omi".

PY_SYS   ?= python3
VENV     ?= .venv
PY       := $(VENV)/bin/python
PORT     ?= 8765
HOST     ?= 127.0.0.1
OMI_ARGS ?=
CLUSTER_ARGS ?= --unit zone --k 6

DS   := dataset
DER  := $(DS)/derived
WEB  := webapp/data
DB   := $(DS)/omi_lazio/omi.sqlite
PBF  := $(lastword $(sort $(wildcard $(DS)/italy-*.osm.pbf) $(wildcard $(DS)/centro-*.osm.pbf)))
SISMA := $(DS)/classificazione_sismica_lazio_2025.csv

OSM_OUT     := $(DER)/osm_comuni_lazio.geojson $(DER)/osm_servizi_lazio.csv
TERR_OUT    := $(WEB)/territorio.json
CLUSTER_OUT := $(WEB)/cluster_zone.json
PRICES_OUT  := $(WEB)/omi.json
PREV_OUT    := $(WEB)/previsioni.json

.PHONY: all help venv omi omi-plan omi-test osm territorio cluster prices previsioni data serve serve-static serve-public llm-test costi status clean clean-all

all: data  ## prepara tutti i dati della web app

help:  ## mostra questo aiuto
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  make %-14s %s\n", $$1, $$2}'
	@echo ""
	@echo "  variabili: PORT=$(PORT) HOST=$(HOST) OMI_ARGS='$(OMI_ARGS)' CLUSTER_ARGS='$(CLUSTER_ARGS)'"
	@echo "  esempi:    make omi OMI_ARGS='--rps 10 --workers 10'"
	@echo "             make serve LLM_PROVIDER=local LLM_MODEL=qwen2.5:7b-instruct"
	@echo "             make serve-public PORT=8080"

# ------------------------------------------------------------------ ambiente
venv: $(VENV)/.ok  ## crea .venv e installa le dipendenze

$(VENV)/.ok: requirements.txt
	test -x $(PY) || $(PY_SYS) -m venv $(VENV)
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt
	touch $@

# ------------------------------------------------------------------ download OMI (lungo, riprendibile)
omi:  ## scarica/aggiorna le quotazioni OMI del Lazio (riprende da dove si era fermato)
	$(PY_SYS) scripts/omi_lazio.py $(OMI_ARGS)

omi-plan:  ## stima quante richieste servono per il download
	$(PY_SYS) scripts/omi_lazio.py --plan $(OMI_ARGS)

omi-test:  ## prova veloce: un solo comune (Guidonia) dal 2023
	$(PY_SYS) scripts/omi_lazio.py --comuni E263 --since 20231

$(DB):
	@echo "Manca $(DB): esegui prima 'make omi' (o 'make omi-test' per una prova)."; exit 1

# ------------------------------------------------------------------ OSM: confini comunali + servizi
osm: $(OSM_OUT)  ## estrae confini comunali e servizi essenziali da OSM

$(OSM_OUT) &: scripts/extract_osm_lazio.py $(PBF) | $(VENV)/.ok
	@test -n "$(PBF)" || { echo "Manca un file dataset/italy-*.osm.pbf (o centro-*.osm.pbf) da Geofabrik"; exit 1; }
	$(PY) scripts/extract_osm_lazio.py --pbf $(PBF)

# ------------------------------------------------------------------ indicatori territoriali + layer mappa
territorio: $(TERR_OUT)  ## rischi (ISPRA, sismica) e servizi per comune e zona OMI

$(TERR_OUT) $(DER)/lazio_comuni_indicatori.csv $(DER)/lazio_zone_omi_indicatori.csv &: \
		scripts/build_territorio.py $(OSM_OUT) $(SISMA) | $(DB) $(VENV)/.ok
	$(PY) -W ignore scripts/build_territorio.py

# ------------------------------------------------------------------ clustering
cluster: $(CLUSTER_OUT)  ## clustering zone OMI, k=6 (prezzi + rischi + servizi)

$(CLUSTER_OUT): scripts/cluster_territorio.py $(TERR_OUT) $(DB) | $(VENV)/.ok
	$(PY) -W ignore scripts/cluster_territorio.py $(CLUSTER_ARGS)

# ------------------------------------------------------------------ quotazioni per la web app
prices: $(PRICES_OUT)  ## esporta le quotazioni OMI per la web app

$(PRICES_OUT) $(WEB)/zones.geojson &: webapp/build_data.py $(DB)
	$(PY_SYS) webapp/build_data.py

# ------------------------------------------------------------------ previsione prezzi
# leggono solo omi.json e territorio.json gia' presenti in webapp/data
previsioni: | $(VENV)/.ok  ## previsione del prezzo al m2 a 1-5 anni con bande (gradient boosting + CQR)
	$(PY) pipeline/build_previsioni.py

data: prices territorio cluster previsioni  ## tutti i dati della web app

# ------------------------------------------------------------------ sito
serve: data llm.env  ## prepara i dati e avvia sito + assistente LLM (porta PORT, default 8765)
	$(PY) server/app.py --port $(PORT) --host $(HOST)

serve-static: data  ## solo il sito, senza assistente (file statici)
	$(PY_SYS) -m http.server $(PORT) --bind $(HOST) -d webapp

llm.env:
	cp llm.env.example llm.env
	@echo "Creato llm.env: inserisci DEEPSEEK_API_KEY oppure imposta LLM_PROVIDER=local"

llm-test:  ## prova l'assistente da terminale con una domanda (Q="...")
	$(PY) server/ask.py "$(or $(Q),Quanto costa una casa a Frascati?)"

costi:  ## stima dei costi dell'assistente per 10.000 richieste/giorno dal log (N=...)
	$(PY_SYS) server/costi.py --richieste $(or $(N),10000)

serve-public:  ## come serve, ma raggiungibile dalla rete locale (HOST=0.0.0.0)
	$(MAKE) serve HOST=0.0.0.0

status:  ## stato del download OMI e dei dati generati
	@$(PY_SYS) -c "import sqlite3; c=sqlite3.connect('file:$(DB)?mode=ro',uri=True); \
	rows=c.execute('SELECT a.sem, a.n, IFNULL(d.n,0) FROM (SELECT sem, COUNT(*) n FROM avail GROUP BY sem) a LEFT JOIN (SELECT sem, COUNT(*) n FROM quotes_done GROUP BY sem) d USING(sem) ORDER BY a.sem DESC').fetchall(); \
	print('semestre  fatto'); [print(f'{s}     {d*100//max(n,1):3d}%  ({d}/{n})') for s,n,d in rows]; \
	print('righe quotazioni:', c.execute('SELECT COUNT(*) FROM quotes').fetchone()[0])" 2>/dev/null || echo "nessun database OMI ($(DB))"
	@ls -la --time-style=+%Y-%m-%d\ %H:%M $(WEB)/*.json $(WEB)/*.geojson 2>/dev/null | awk '{print $$5/1e6 " MB\t" $$6 " " $$7 "\t" $$8}'

# ------------------------------------------------------------------ pulizia
clean:  ## cancella i dati generati per la web app (non tocca download e dati sorgente)
	rm -rf $(WEB)

clean-all: clean  ## cancella anche i derivati (OSM, indicatori, cluster). Il DB OMI resta.
	rm -rf $(DER)
