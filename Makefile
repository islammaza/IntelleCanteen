# Makefile for IntelliCanteen

.PHONY: help clean install setup test lint format run train predict evaluate docs

help:
	@echo "IntelliCanteen Development Commands"
	@echo ""
	@echo "Installation & Setup:"
	@echo "  make install         - Install all dependencies"
	@echo "  make install-dev     - Install dev dependencies"
	@echo "  make setup           - Setup project (install + config)"
	@echo ""
	@echo "Development:"
	@echo "  make lint            - Run linters"
	@echo "  make format          - Format code"
	@echo "  make test            - Run tests"
	@echo "  make test-cov        - Run tests with coverage"
	@echo ""
	@echo "Pipeline:"
	@echo "  make data            - Run data pipeline"
	@echo "  make train           - Train models"
	@echo "  make predict         - Generate predictions"
	@echo "  make evaluate        - Evaluate models"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean           - Clean build artifacts"
	@echo "  make docs            - Build documentation"
	@echo "  make run             - Run development server"
	@echo ""

# Installation targets
install:
	pip install --upgrade pip
	pip install -r requirements.txt

install-dev:
	pip install --upgrade pip
	pip install -r requirements.txt -r requirements-dev.txt

setup: install
	python setup.py develop

# Code quality targets
lint:
	@echo "Running linters..."
	pylint src/ --exit-zero
	flake8 src/ --count --statistics
	mypy src/ --ignore-missing-imports

format:
	@echo "Formatting code..."
	black src/ notebooks/
	isort src/ notebooks/

test:
	@echo "Running tests..."
	pytest tests/ -v

test-cov:
	@echo "Running tests with coverage..."
	pytest tests/ --cov=src --cov-report=html --cov-report=term

# Data pipeline targets
data:
	@echo "Running data pipeline..."
	jupyter nbconvert --to notebook --execute notebooks/01_data_integration.ipynb
	jupyter nbconvert --to notebook --execute notebooks/02_calendar_demand_features.ipynb

train:
	@echo "Training models..."
	python src/models/train.py --config config/config.yaml

predict:
	@echo "Generating predictions..."
	python src/models/predict.py

evaluate:
	@echo "Evaluating models..."
	python src/models/evaluate.py

# Development server
run:
	@echo "Starting development server..."
	uvicorn src.api:app --reload --host 0.0.0.0 --port 5000

# Documentation
docs:
	@echo "Building documentation..."
	sphinx-build -b html docs/ docs/_build/

# Utilities
clean:
	@echo "Cleaning build artifacts..."
	find . -type d -name __pycache__ -exec rm -r {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -r {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -r {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -r {} + 2>/dev/null || true
	find . -type d -name ".coverage" -exec rm -r {} + 2>/dev/null || true
	rm -rf build/ dist/
	@echo "Cleaned!"

# Combined targets
all: clean install lint test train

dev-setup: install-dev setup lint
	@echo "Development environment ready!"
