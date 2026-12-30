# QuantLab Architecture

## 1. Overview

QuantLab is a local-first quantitative research and financial data analysis platform written in Python.

Its architecture separates data ingestion, quantitative calculations, persistence, and API delivery into independent modules.

## 2. High-Level Architecture

    QuantLab
       |
       +---- Data Layer
       |       |
       |     OHLCV Import
       |
       +---- Core Engine
       |       |
       |     Analytics
       |     Risk
       |     Portfolio
       |
       +---- API Layer
       |       |
       |     Dataset API
       |     Portfolio API
       |
       +---- Dataset Registry
                  |
                SQLite

## 3. Module Responsibilities

### quantlab/data/

Responsible for importing and validating financial datasets.

- OHLCV CSV loading.
- Column and data-type validation.
- Timestamp validation.
- Duplicate timestamp detection.
- OHLC relationship validation.
- Chronological sorting.

### quantlab/core/

Contains independent quantitative calculation engines.

**analytics.py**
- Periodic returns.
- Cumulative returns.
- Simple moving averages.
- Exponential moving averages.
- Rolling volatility.
- Statistical summaries.

**risk.py**
- Maximum drawdown.
- Sharpe ratio.
- Sortino ratio.
- Calmar ratio.
- Input validation and annualisation.

**portfolio.py**
- Weighted portfolio returns.
- Cumulative portfolio returns.
- Portfolio volatility.
- Correlation matrices.
- Covariance matrices.

### quantlab/database/

Responsible for dataset registration and metadata persistence.

The SQLite dataset registry stores:

- Dataset filename.
- SHA-256 file hash.
- Number of observations.
- Start and end dates.
- Import timestamp.

### quantlab/api/

Provides HTTP access through FastAPI.

**main.py**
- Application initialization.
- API router registration.
- Health endpoint.

**datasets.py**
- Dataset registration.
- Dataset listing.
- Dataset analytics.
- Dataset risk analysis.

**portfolio.py**
- Portfolio analysis.
- Correlation analysis.
- Covariance analysis.
- Request validation.

### quantlab/desktop/

Reserved for future desktop-interface development. A functional desktop application is not currently implemented.

## 4. Data Flow

### Dataset Workflow

1. A CSV dataset is supplied.
2. The OHLCV importer validates its structure and values.
3. Valid data is registered in the SQLite registry.
4. Dataset metadata and SHA-256 fingerprint are stored.
5. API endpoints expose dataset information and analytical results.

### Portfolio Workflow

1. Asset return observations are submitted to the portfolio API.
2. Pydantic validates the request structure and numeric inputs.
3. The portfolio engine validates observations and weights.
4. Quantitative calculations are performed using Pandas and NumPy.
5. Results are returned as JSON responses.

## 5. Validation and Reliability

QuantLab applies validation at multiple levels:

- Dataset-level validation during CSV ingestion.
- Numerical validation inside analytical engines.
- Portfolio weight and observation validation.
- Strict API request validation.
- Automated unit and API tests.

Invalid, non-finite, or structurally inconsistent inputs are rejected rather than silently accepted.

## 6. Risk Metric Assumptions

Risk calculations use explicit annualisation assumptions.

The default annualisation factor is 252 periods per year.

The Sharpe and Sortino calculations use an annual risk-free rate converted into a periodic rate.

Annualised metrics based on limited observations can be unstable. The API exposes data-quality warnings when fewer than 30 return observations are available.

## 7. Persistence and Local Execution

QuantLab uses SQLite for its dataset registry.

The local database is stored under the datasets directory and is excluded from Git tracking.

The API is designed to run locally using Uvicorn and binds to the loopback interface in the documented development configuration.

## 8. Testing Strategy

The test suite covers:

- OHLCV ingestion and validation.
- Dataset registry operations.
- Analytical calculations.
- Risk calculations.
- Portfolio calculations.
- Dataset API behavior.
- Portfolio API behavior.

Pytest is used for automated testing, while Ruff performs static lint checks.

## 9. Current Scope and Limitations

Currently implemented:

- CSV-based OHLCV ingestion.
- Dataset metadata registration.
- Quantitative analytics.
- Risk metrics.
- Long-only portfolio analytics.
- REST API endpoints.

Not currently implemented:

- Live market data ingestion.
- Broker connectivity.
- Real-money trade execution.
- A completed desktop interface.
- Distributed or cloud deployment.

QuantLab is an educational quantitative research platform, not an investment advisory or automated trading system.
