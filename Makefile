WEEK ?= 2026-W47
SRC ?= data/base

.PHONY: up down healthcheck simulate weekly serve test lint

up:
	docker compose -f docker/docker-compose.yml up -d

down:
	docker compose -f docker/docker-compose.yml down

healthcheck:
	python scripts/healthcheck.py

simulate:
	python -m clmlops.data.simulate_weeks --src $(SRC) --weeks 6 --start-week 46 --drift-from 3 --drift night --per-week 300 --out data/raw/weeks

weekly:
	python -m clmlops.pipeline.weekly --week $(WEEK)

serve:
	uvicorn clmlops.serve.app:app --host 0.0.0.0 --port 8000

test:
	pytest -q -m "not slow"

lint:
	ruff check src tests
