# ===========================================================================
# Convenience targets for the live lab. Run `make help` for the list.
#
# `PY` points at the venv's python so you don't have to activate it first.
# Override on the command line if your venv lives elsewhere:  make PY=python run-collector
# ===========================================================================
PY ?= .venv/bin/python
STREAMLIT ?= .venv/bin/streamlit

.PHONY: help venv up down init workload collector dashboard snapshot calm vacuum-lag scan-storm flood reset psql

help:               ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:               ## Create the venv and install Python deps
	python3.13 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt
	@echo "venv ready."

up:                 ## Start PostgreSQL (Docker) and wait for it to be healthy
	docker compose up -d
	@echo "waiting for PostgreSQL to be healthy ..."
	@until [ "$$(docker inspect -f '{{.State.Health.Status}}' elephant_lab_pg 2>/dev/null)" = "healthy" ]; do sleep 1; done
	@echo "PostgreSQL is up on localhost:5444 (user/pass/db = lab)."

init:               ## Create schema + seed data (run once after `up`)
	$(PY) bin/init_db.py

down:               ## Stop PostgreSQL and DELETE its data volume
	docker compose down -v

workload:           ## Run the load generator (own terminal)
	$(PY) bin/run_workload.py

collector:          ## Run the metrics collector (own terminal)
	$(PY) bin/run_collector.py

dashboard:          ## Launch the Streamlit dashboard
	$(STREAMLIT) run dashboard/app.py

snapshot:           ## Render the current ML view to output/*.png (headless)
	$(PY) bin/snapshot.py

# --- scenario shortcuts (same as the dashboard buttons) --------------------
calm:               ## Knob: reset to the calm baseline
	$(PY) bin/control.py calm
vacuum-lag:         ## Knob: induce vacuum lag (churn)
	$(PY) bin/control.py vacuum-lag
scan-storm:         ## Knob: induce a seq-scan storm
	$(PY) bin/control.py scan-storm
flood:              ## Knob: induce a connection flood
	$(PY) bin/control.py connection-flood
vacuum:             ## Fix: VACUUM lab_events
	$(PY) bin/control.py vacuum

psql:               ## Open a psql shell into the lab database
	docker exec -it elephant_lab_pg psql -U lab -d lab
