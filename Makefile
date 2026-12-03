EDGE := uv run --project edge

.PHONY: setup samples demo gifs test lint

setup:  ## Install Python 3.12 and all dependencies
	uv sync --project edge --extra ml

samples:  ## Download the demo clips from Pexels
	./scripts/fetch_samples.sh

demo: setup samples  ## Analyse every demo clip, then build outputs/report.html
	@$(EDGE) cleanscan-edge demo
	@echo "Open outputs/report.html in a browser. Each clip's video is outputs/<clip>/annotated.mp4"

gifs:  ## Make the README GIFs from the demo videos (run make demo first)
	$(EDGE) python scripts/make_gifs.py

test:
	$(EDGE) pytest -q edge/tests

lint:
	$(EDGE) ruff check edge ml scripts
	$(EDGE) ruff format --check edge ml scripts
