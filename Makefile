# ──────────────────────────────────────────────────────────────────────────────
#  DermRAG — Makefile
#  Usage: make <target>  [PROVIDER=bge_m3|voyage|gemini]
# ──────────────────────────────────────────────────────────────────────────────

PROVIDER ?= bge_m3

.PHONY: help install setup status ingest ingest-voyage ingest-gemini ingest-reset query ui eval clean

help:
	@echo ""
	@echo "  DermRAG — Dermatology Board Study Guide"
	@echo ""
	@echo "  Setup"
	@echo "    make install           Install all Python dependencies"
	@echo "    make setup             Copy .env.example → .env"
	@echo ""
	@echo "  Ingestion (parse + embed + store)"
	@echo "    make ingest            Ingest with BGE-M3  (default, recommended)"
	@echo "    make ingest-voyage     Ingest with Voyage AI voyage-4-large"
	@echo "    make ingest-gemini     Ingest with Gemini embedding-001"
	@echo "    make ingest PROVIDER=voyage  (same as above, explicit)"
	@echo "    make ingest-reset      Wipe + re-ingest current PROVIDER"
	@echo "    make status            Show which providers are indexed"
	@echo ""
	@echo "  Query"
	@echo "    make query             Interactive CLI (uses PROVIDER)"
	@echo "    make ui                Launch Streamlit study guide"
	@echo ""
	@echo "  Evaluation"
	@echo "    make eval              Run evaluation suite"
	@echo ""
	@echo "  Cleanup"
	@echo "    make clean             Remove all ChromaDB data"
	@echo ""

install:
	pip install -r requirements.txt

setup:
	@if [ ! -f .env ]; then cp .env.example .env && echo "✅ Created .env — fill in your API keys."; \
	else echo ".env already exists."; fi

status:
	python ingest.py --status

ingest:
	python ingest.py --provider $(PROVIDER)

ingest-voyage:
	python ingest.py --provider voyage

ingest-gemini:
	python ingest.py --provider gemini

ingest-bge:
	python ingest.py --provider bge_m3 

ingest-reset:
	python ingest.py --provider $(PROVIDER) --reset

query:
	python query.py --provider $(PROVIDER) --interactive

ui:
	streamlit run ui/app.py

eval:
	python evaluation/eval_pipeline.py

clean:
	rm -rf data/chroma_db/*
	@echo "ChromaDB cleared. Run 'make ingest' to rebuild."
