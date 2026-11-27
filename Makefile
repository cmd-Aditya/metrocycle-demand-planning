.PHONY: pipeline test lint

pipeline:
	python -m metrocycle.pipeline

test:
	python -m pytest tests/ -q

lint:
	ruff check src tests
