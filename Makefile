.DEFAULT_GOAL := ci
.NOTPARALLEL:

.PHONY: install lint test validate knowledge-gate gate build ci

install:
	python -m pip install -r requirements.txt -r requirements-serving.txt
	python -m pip install --no-deps -e .

lint:
	ruff check src tests

test:
	pytest -q

validate:
	recs-validate

knowledge-gate:
	python -m recs.knowledge_release check-proposal --release kg-v1.1 --taxonomy-change knowledge/releases/kg-v1.1-taxonomy.csv

gate:
	recs-gate

build:
	docker compose build api

# Run the CI checks in order; stop on the first failure.
ci: lint test validate knowledge-gate gate
