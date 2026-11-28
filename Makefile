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
