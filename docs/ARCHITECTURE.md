# QuantLab Architecture

## 1. Overview

QuantLab is a local-first quantitative research and financial data analysis platform built with Python.

Its architecture separates data ingestion, persistence, quantitative calculations, research workflows, and HTTP delivery into modular components.

The project is designed for educational quantitative research, reproducibility, numerical validation, and software engineering practice.

## 2. High-Level Architecture

    QuantLab
    |
    +-- Data Layer
    |   +-- OHLCV Import
    |   +-- Dataset Export
    |   +-- Dataset Snapshots
    |
    +-- Core Engine
    |   +-- Analytics
    |   +-- Risk
    |   +-- Portfolio Calculations
    |
    +-- Research Engine
    |   +-- Feature Engineering
    |   +-- Backtesting
    |   +-- Experiment Management
    |   +-- Portfolio Optimisation
    |
    +-- Persistence Layer
    |   +-- Dataset Registry
    |   +-- Experiment Registry
    |
    +-- API Layer
    |   +-- Dataset API
    |   +-- Experiment API
    |   +-- Portfolio API
    |
    +-- Browser Dashboard
        +-- HTML
        +-- CSS
        +-- JavaScript

## 3. Module Responsibilities

### quantlab/data/

Responsible for dataset ingestion, validation, export, and snapshot management.

- OHLCV CSV importing.
- Column and data-type validation.
- Timestamp validation and chronological ordering.
- Duplicate timestamp detection.
- OHLC relationship validation.
- Dataset export and integrity checks.
- Dataset snapshots and restoration.

### quantlab/core/

Contains independent quantitative calculation engines.

**analytics.py**
- Periodic and cumulative returns.
- Simple moving averages.
- Exponential moving averages.
- Rolling volatility.
- Statistical summaries.

**risk.py**
- Maximum drawdown.
- Sharpe ratio.
- Sortino ratio.
- Calmar ratio.
- Annualisation assumptions and validation.

**portfolio.py**
- Weighted portfolio returns.
- Cumulative portfolio returns.
- Annualised portfolio volatility.
- Correlation matrices.
- Covariance matrices.
- Portfolio input and numerical validation.

### quantlab/research/

Contains research-oriented functionality built on the data and core calculation layers.

**features.py**
- Price-based feature engineering.
- Configurable feature windows.

**backtesting.py**
- Long-only target-exposure backtesting.
- Next-period position execution.
- Transaction fee and slippage assumptions.
- Equity curve generation.
- Return, volatility, Sharpe, drawdown, turnover, and transaction-cost metrics.

**experiments.py**
- Experiment configuration.
- Experiment record structures.

**portfolio.py**
- Long-only portfolio optimisation.
- Minimum-variance objective.
- Maximum-Sharpe objective.
- Efficient frontier generation.
- Portfolio weights and performance metrics.

### quantlab/database/

Responsible for persistent metadata storage using SQLite.

**registry.py**
- Dataset registration.
- Dataset metadata.
- SHA-256 fingerprints.
- Dataset version and lineage information.

**experiments.py**
- Experiment registry.
- Experiment persistence and retrieval.

### quantlab/api/

Provides HTTP access through FastAPI.

**main.py**
- Application initialization.
- Router registration.
- Static dashboard mounting.
- Health endpoint.
- Dashboard route.

**datasets.py**
- Dataset registration.
- Dataset listing.
- Dataset analytics.
- Dataset risk analysis.

**experiments.py**
- Experiment creation.
- Experiment listing.
- Experiment retrieval.

**portfolio.py**
- Portfolio analysis.
- Correlation analysis.
- Covariance analysis.
- Request validation.

### quantlab/desktop/

Contains the local research dashboard frontend.

- `static/index.html`: Dashboard structure.
- `static/style.css`: Dashboard styling.
- `static/app.js`: Dashboard interaction and API communication.

The dashboard is served by FastAPI at `/dashboard`. It is a browser-based interface, not a completed native desktop application.

## 4. Data Flow

### Dataset Workflow

1. A CSV dataset is supplied.
2. The OHLCV importer validates its structure and values.
3. Valid data is registered in the SQLite dataset registry.
4. Dataset metadata and integrity fingerprints are stored.
5. Dataset snapshots and export functionality support data management.
6. API endpoints expose dataset information and analytical results.

### Research Workflow

1. Historical market data is supplied to the research components.
2. Features can be generated from price data.
3. Research configurations describe experiment settings.
4. Backtesting evaluates supplied target-exposure signals under configured assumptions.
5. Portfolio research calculates optimisation results and efficient-frontier portfolios.
6. Experiment records can be stored and retrieved through the experiment registry and API.

### Portfolio API Workflow

1. Asset return observations are submitted.
2. Pydantic validates request structures and numeric inputs.
3. The portfolio engine validates observations and weights.
4. Pandas and NumPy perform quantitative calculations.
5. Results are returned as JSON responses.

## 5. Validation and Reliability

QuantLab applies validation at multiple levels:

- Dataset-level validation during CSV ingestion.
- Data integrity checks and SHA-256 fingerprinting.
- Numerical validation inside analytical engines.
- Portfolio observation and weight validation.
- Strict API request validation.
- Storage error handling.
- Protection against non-finite numerical results and overflow.
- Automated unit and API regression tests.

Invalid, non-finite, or structurally inconsistent inputs are rejected rather than silently accepted.

## 6. Quantitative Assumptions

The default annualisation factor for relevant daily-return calculations is 252 periods per year.

Risk and portfolio metrics depend on the frequency, quality, and completeness of the supplied observations.

Backtesting includes configurable transaction fees and slippage. Positions use next-period execution to avoid applying the current signal to the same period's return.

Portfolio optimisation currently uses long-only weights constrained between zero and one, with weights summing to one.

These assumptions are simplified research models and do not represent all real-world market conditions.

## 7. Persistence and Local Execution

QuantLab uses SQLite for dataset and experiment metadata.

Dataset storage, snapshots, and registry operations are handled by dedicated modules.

The FastAPI application serves the local dashboard and API endpoints. The documented development configuration binds Uvicorn to the loopback interface.

The project does not require distributed infrastructure for its documented local workflow.

## 8. API and Dashboard

The FastAPI application registers dataset, experiment, and portfolio routers.

Main interfaces:

- `/`: Health check.
- `/datasets/`: Dataset listing.
- `/datasets/register`: Dataset registration.
- `/datasets/{filename}/analytics`: Dataset analytics.
- `/datasets/{filename}/risk`: Dataset risk metrics.
- `/datasets/id/{dataset_id}/lineage`: Dataset lineage.
- `/datasets/{filename}/versions`: Dataset version listing.
- `/datasets/{filename}/versions/{version}`: Dataset version record.
- `/datasets/{filename}/versions/{version}/download`: Snapshot download.
- `/experiments/`: Experiment creation and listing.
- `/experiments/{experiment_id}`: Experiment retrieval.
- `/portfolio/analyse`: Portfolio analysis.
- `/portfolio/correlation`: Correlation analysis.
- `/portfolio/covariance`: Covariance analysis.
- `/dashboard`: Browser-based research dashboard.
- `/docs`: Interactive API documentation.

## 9. Testing Strategy

Pytest is used for automated testing.

The test suite covers:

- OHLCV ingestion and validation.
- Dataset import and export.
- Snapshot and registry operations.
- Dataset lineage and integrity.
- Analytical calculations.
- Risk calculations.
- Portfolio calculations and optimisation.
- Backtesting.
- Experiment persistence and API behavior.
- Dataset and portfolio API behavior.
- Dashboard integration.

Ruff is used for linting and formatting checks.

## 10. Current Scope and Limitations

Implemented capabilities include:

- CSV-based OHLCV ingestion.
- Dataset validation, registration, and fingerprinting.
- Dataset export and snapshots.
- Dataset lineage and provenance.
- Quantitative analytics and risk metrics.
- Portfolio analytics.
- Research feature engineering.
- Long-only backtesting.
- Research experiment registry.
- Portfolio optimisation and efficient frontier analysis.
- FastAPI endpoints.
- Local browser-based research dashboard.

Not currently implemented:

- Live market data ingestion.
- Broker connectivity.
- Real-money trade execution.
- Automated live trading.
- A completed native desktop application.
- Distributed or cloud deployment.
- Production-certified financial modelling.

QuantLab is an educational quantitative research and software engineering platform. Its calculations are research outputs, not personalised investment recommendations or guarantees of financial performance.
