PYTHON ?= python3

.PHONY: help fetch-emotions fetch-humor fetch-music fetch-vision fetch-all build-site serve-site verify

help:
	@echo "Instincts Over One Map — Monorepo Build Targets"
	@echo "  make fetch-emotions   Download EmpatheticDialogues & GoEmotions into corpora/"
	@echo "  make fetch-humor      Download Jester, Reddit Jokes, Humicroedit, Short Jokes"
	@echo "  make fetch-music      Download music/NHS2/sealed6 audio manifest"
	@echo "  make fetch-vision     Download AVA real human-rated photo aesthetics split"
	@echo "  make fetch-all        Download all public evaluation corpora"
	@echo "  make build-site       Regenerate site/site_data.json from local NPZ + layer map"
	@echo "  make serve-site       Preview site/ locally at http://localhost:8765"
	@echo "  make verify           Syntax-check all scripts in data/ and experiments/"

fetch-emotions:
	$(PYTHON) data/fetch_emotions.py

fetch-humor:
	$(PYTHON) data/fetch_humor_base.py
	$(PYTHON) data/fetch_humor_extra.py

fetch-music:
	$(PYTHON) data/fetch_music.py

fetch-vision:
	$(PYTHON) data/fetch_vision.py

fetch-all: fetch-emotions fetch-humor fetch-music fetch-vision

build-site:
	$(PYTHON) scripts/build_site_data.py

serve-site:
	$(PYTHON) -m http.server 8765 --directory site

verify:
	$(PYTHON) -m py_compile data/*.py scripts/*.py experiments/lib/*.py experiments/emotions/*.py experiments/humor/*.py experiments/music/*.py experiments/vision/*.py
	@echo "All scripts compiled cleanly."
