# Thin wrappers around the documented commands.
.PHONY: install train app test lint report robustness all clean

install:
	pip install -r requirements.txt -r requirements-dev.txt

train:
	python train.py

app:
	streamlit run app/dashboard.py

test:
	pytest

lint:
	ruff check .

robustness:
	python scripts/robustness_eval.py

report:
	python generate_report.py

all: lint test train robustness report

clean:
	rm -rf artifacts/cache artifacts/*.log .pytest_cache .ruff_cache
