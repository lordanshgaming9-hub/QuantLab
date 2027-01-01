# QuantLab

**A local-first quantitative research and financial data analysis platform built with Python.**

QuantLab is an educational quantitative research project designed to explore financial time-series data, portfolio analytics, risk measurement, and API-based data analysis.

The project emphasizes modular architecture, input validation, reproducibility, and automated testing.

## Features

### 1. Market Data Management
- OHLCV CSV data importing.
- Data validation and consistency checks.
- SHA-256 dataset fingerprinting.
- SQLite-based dataset registry.
- Dataset package import and export.
- Export package integrity verification.
- Versioned dataset snapshots.
- SHA-256 snapshot integrity verification.
- Dataset version retrieval and restoration.

### 2. Quantitative Analytics
- Simple and exponential moving averages.
- Periodic and cumulative returns.
- Rolling volatility.
- Statistical summary metrics.

### 3. Risk Analytics
- Maximum drawdown.
- Sharpe ratio.
- Sortino ratio.
- Calmar ratio.
- Annualisation assumptions and data-quality warnings.

### 4. Portfolio Analytics
- Weighted portfolio returns.
- Cumulative portfolio performance.
- Annualised portfolio volatility.
- Correlation matrices.
- Covariance matrices.
- Long-only portfolio weights.

### 5. REST API

Built using FastAPI.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Health check |
| GET | `/datasets/` | List registered datasets |
| POST | `/datasets/register` | Register a dataset |
| GET | `/datasets/{filename}/analytics` | Dataset analytics |
| GET | `/datasets/{filename}/risk` | Dataset risk metrics |
| GET | `/datasets/id/{dataset_id}/lineage` | Dataset lineage |
| GET | `/datasets/{filename}/versions` | List dataset versions |
| GET | `/datasets/{filename}/versions/{version}` | Retrieve a dataset version record |
| GET | `/datasets/{filename}/versions/{version}/download` | Download a dataset version snapshot |
| POST | `/portfolio/analyse` | Portfolio analysis |
| POST | `/portfolio/correlation` | Asset correlation |
| POST | `/portfolio/covariance` | Asset covariance |
| POST | `/experiments/` | Create an experiment |
| GET | `/experiments/` | List experiments |
| GET | `/experiments/{experiment_id}` | Retrieve an experiment |

Interactive API documentation is available at `/docs` when the local server is running.

### 6. Research Engine

**Feature Engineering**
- Price-based feature generation.
- Configurable feature windows.

**Backtesting**
- Long-only target-exposure backtesting.
- Next-period execution.
- Configurable transaction fees and slippage.
- Equity curve and performance metrics.

**Experiment Management**
- Experiment configurations and records.
- Persistent experiment registry.
- Experiment creation and retrieval through the API.

**Portfolio Optimisation**
- Minimum-variance optimisation.
- Maximum-Sharpe optimisation.
- Long-only portfolio constraints.
- Efficient frontier generation.

### 7. Research Dashboard

- Local browser-based interface.
- Dataset, experiment, and portfolio views.
- API-backed data presentation.

Dashboard: `/dashboard`

This is a browser-based interface, not a native desktop application.

## Dashboard Screenshots

The following screenshots show the local QuantLab interface using clearly labelled synthetic demonstration data.

### Overview
![QuantLab Overview](docs/screenshots/01-overview.png)

### Dataset Management
![QuantLab Datasets](docs/screenshots/02-datasets.png)

### Dataset Analytics and Risk
![QuantLab Dataset Analysis](docs/screenshots/03-dataset-analysis.png)

### Portfolio Analysis
![QuantLab Portfolio](docs/screenshots/04-portfolio.png)

### Experiment Registry
![QuantLab Experiments](docs/screenshots/05-experiments.png)

## Technology Stack

- Python 3.12+
- NumPy
- Pandas
- SciPy
- FastAPI
- Pydantic
- SQLite
- Pytest
- Ruff

## Project Structure

```text
QuantLab/
├── docs/
│   └── ARCHITECTURE.md
├── quantlab/
│   ├── api/
│   ├── core/
│   ├── data/
│   ├── database/
│   ├── desktop/
│   │   └── static/
│   └── research/
├── tests/
│   └── research/
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

Runtime datasets and SQLite databases are stored locally and excluded from version control.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd QuantLab
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements-dev.txt
```

## Running the API

```bash
uvicorn quantlab.api.main:app --host 127.0.0.1 --port 8000
```

Open the interactive documentation:

`http://127.0.0.1:8000/docs`

## Running QuantLab

Start the local server:

```bash
uvicorn quantlab.api.main:app --host 127.0.0.1 --port 8000
```

- Dashboard: http://127.0.0.1:8000/dashboard
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/

## Running Tests

```bash
pytest -q
ruff check .
```

## Responsible Use

QuantLab is an educational software and quantitative research project.

Its analytical outputs depend on the quality, frequency, and completeness of supplied data. Risk and performance metrics are mathematical estimates, not guarantees of future outcomes. Annualised statistics based on limited observations can be particularly unreliable.

The project does not provide personalized investment recommendations or guarantee financial performance.

## Development Status

**QuantLab 1.0.0 — First Stable Release**

The first stable release has been published on GitHub.

Completed capabilities:
- Dataset registration, import/export, versioning and lineage.
- Quantitative analytics and risk metrics.
- Feature engineering and historical backtesting.
- Experiment management and persistence.
- Portfolio optimisation and efficient frontier analysis.
- FastAPI endpoints and local browser dashboard.
- Integration testing, reliability improvements and release documentation.

### Verified Release Checks

At the final release verification:
- 317 automated tests passed.
- Ruff lint checks passed.
- Python compilation checks passed.
- Git whitespace checks passed.
- Six runtime endpoint smoke tests passed.

See [Architecture Documentation](docs/ARCHITECTURE.md) for implementation details and design decisions.

---

**Project:** QuantLab
**Language:** Python
**Purpose:** Educational quantitative research and software engineering
