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
| POST | `/portfolio/analyse` | Portfolio analysis |
| POST | `/portfolio/correlation` | Asset correlation |
| POST | `/portfolio/covariance` | Asset covariance |

Interactive API documentation is available at `/docs` when the local server is running.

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
├── quantlab/
│   ├── api/
│   ├── core/
│   ├── data/
│   ├── database/
│   └── desktop/
├── datasets/
│   ├── raw/
│   └── processed/
├── tests/
├── pyproject.toml
└── README.md
```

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

The initial analytics, risk, portfolio, dataset registry, and REST API components have been implemented.

Completed capabilities include dataset versioning, import/export, lineage, research experiments, backtesting, portfolio optimisation, efficient frontier analysis, and a local research dashboard. Current development focuses on integration testing, reliability, documentation, and release hardening.

---

**Project:** QuantLab
**Language:** Python
**Purpose:** Educational quantitative research and software engineering
