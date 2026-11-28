PY := learning/.venv-learning/bin/python
EXP2_PY := experiments/02_bad_autoencoding/.venv/bin/python

.PHONY: golden-capture test-fast test-exp2 verify test-gpu

golden-capture:
	$(PY) tests/golden/capture.py

test-fast:
	$(PY) -m pytest -q -m "not gpu"

test-exp2:
	cd experiments/02_bad_autoencoding && .venv/bin/python -m pytest -q

verify: test-fast test-exp2

test-gpu:
	$(PY) -m pytest -q -m gpu

report:
	$(PY) scripts/report_run.py $(RUN)

compare-ppl:
	$(PY) scripts/compare_ppl.py \
		--column '1024=experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1/train.log' \
		--column '2048=experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_mid2048/metrics.jsonl' \
		--column '5120=experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_mid5120/metrics.jsonl' \
		--column '5120ext=experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_mid5120_3000/metrics.jsonl' \
		--delta-from 1024

backfill-1024:
	$(PY) scripts/backfill_legacy_metrics.py \
		--log experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1/train.log \
		--output experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1/metrics.jsonl
