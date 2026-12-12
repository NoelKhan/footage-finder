PY ?= .venv/bin/python
BASE ?= $(shell command -v python3.13 || command -v python3)

.PHONY: setup live test ci sample
setup:
	test -x $(PY) || $(BASE) -m venv .venv
	$(PY) -m pip install -q -r requirements.txt

live: setup
	$(PY) -m pip install -q -r requirements-live.txt

test:
	PYTHONPATH=src $(PY) -m pytest -q -p no:cacheprovider

ci:
	bash ci/run.sh

sample:
	bin/ff sample .data/sample
