# Online Shoppers MLOps — dev automation (Week-3 CI/CD pattern).
# `make check` runs exactly what CI runs (.github/workflows/ci.yml): lint + tests.
# Lint targets the production code (src/ tests/); the EDA notebook is exploration.
.PHONY: install lint format test check run viz clean help

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  %-10s %s\n", $$1, $$2}'

install:  ## install pinned deps + the package (editable)
	pip install -r requirements.txt
	pip install -e .

lint:  ## lint production code (ruff)
	ruff check src tests

format:  ## auto-format production code
	ruff format src tests

test:  ## run the test suite with coverage
	pytest

check: lint test  ## what CI runs: lint + tests

run:  ## run the full Kedro pipeline
	kedro run

viz:  ## render the pipeline DAG
	kedro viz run

clean:  ## remove run artifacts and caches
	rm -rf .pytest_cache .ruff_cache mlruns
