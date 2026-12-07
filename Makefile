.PHONY: start backend frontend build

PYTHON ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn

start:
	@echo "Starting TechTranslate backend (http://127.0.0.1:8000) and frontend (http://localhost:5173)..."
	@bash -c 'trap "kill 0" INT TERM EXIT; \
		$(UVICORN) techtranslate.api.main:app --reload --port 8000 & \
		npm --prefix frontend run dev & \
		wait'

backend:
	$(UVICORN) techtranslate.api.main:app --reload --port 8000

frontend:
	npm --prefix frontend run dev

build:
	npm --prefix frontend run build
