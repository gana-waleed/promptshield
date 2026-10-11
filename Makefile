# PromptShield - Python 3.10+ standard library only, no pip packages.
#
#   make test      run the unit tests (python -m unittest)
#   make demo      run the e-mail-assistant demo and refresh examples/demo-output.txt
#   make data      download the public datasets into data/raw/ (verified by SHA-256)
#   make crafted   (re)build the crafted dataset
#   make train     train the classifier and save promptshield/model/classifier.json
#   make eval      evaluate on the held-out test split and refresh examples/evaluation.txt
#   make examples  refresh both example outputs
#   make clean     remove caches and downloaded data

PYTHON ?= python3

.PHONY: test demo data crafted train eval examples clean help

help:
	@sed -n 's/^#   //p' Makefile

test:
	$(PYTHON) -m unittest discover -s tests -t .

demo:
	$(PYTHON) -m promptshield demo | tee examples/demo-output.txt

data:
	$(PYTHON) tools/download_datasets.py

crafted:
	$(PYTHON) tools/build_crafted.py

train: crafted
	$(PYTHON) -m promptshield train

eval:
	$(PYTHON) -m promptshield eval | tee examples/evaluation.txt

examples: demo eval

clean:
	rm -rf data/raw
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
