.PHONY: pipeline backend frontend test lint

pipeline:
	python -m metrocycle.pipeline

backend:
	uvicorn backend.main:app --reload

frontend:
	cd frontend && npm run dev

test:
	python -m pytest tests/ -q

lint:
	ruff check src backend tests
