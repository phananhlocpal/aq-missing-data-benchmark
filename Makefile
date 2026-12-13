PYTHON ?= python
WORKERS ?= 4

.PHONY: setup data test smoke benchmark analyze

setup:           ## Python dependencies and the pinned third-party forecasters
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) scripts/setup_third_party.py

data:            ## download and process the three networks
	$(PYTHON) scripts/prepare_data.py

test:
	$(PYTHON) -m pytest -q

smoke:           ## CPU check of one pipeline (about a minute), not a result
	$(PYTHON) scripts/train_forecaster.py --model PatchTST --strategy mask --aug 1 --dataset shanghai_confirmation \
		--out runs/smoke --cpu --max-batches 3 --epochs 1 --max-origins 300

benchmark:       ## all stages (imputers, 389 forecaster runs, BiTGraph, reference) on a CUDA GPU (resumable)
	$(PYTHON) scripts/run_benchmark.py run --workers $(WORKERS)

analyze:         ## every table in results/
	$(PYTHON) scripts/analyze.py
