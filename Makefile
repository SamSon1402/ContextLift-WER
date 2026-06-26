.PHONY: install dev test eval bench clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,neural]"

test:
	pytest -q

eval:
	contextlift eval --config configs/medical_fr.yaml --show-rows

bench:
	contextlift bench

clean:
	rm -rf runs/*.json .pytest_cache **/__pycache__
