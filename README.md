# Fraud Detection System for a Digital Payments Platform

## About

This project explores how a digital payments platform can identify potentially fraudulent transactions while keeping unnecessary reviews manageable. The notebook cleans a simulated transaction dataset, compares supervised and unsupervised models, evaluates performance with fraud-aware metrics, selects a decision threshold using error costs, and provides a reusable function to score an individual transaction as approve, review, or block.

The project is an educational analysis, not a production payment service. Its dataset is simulated and contains no real customer or payment records.

## Project contents

- `fraud_detection_project.ipynb` ? complete analysis for Tasks 1?5
- `data/transactions_project.csv` ? provided simulated transaction dataset
- `build_notebook.py` ? notebook generation script
- `setup.py` ? Python dependencies and project settings

## Setup

1. Install the libraries listed in `setup.py` or use Google Colab.
2. Keep `transactions_project.csv` in the `data/` directory.
3. Open `fraud_detection_project.ipynb` and run all cells from top to bottom.
