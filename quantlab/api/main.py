from fastapi import FastAPI

from quantlab.api.datasets import router as datasets_router
from quantlab.api.experiments import router as experiments_router
from quantlab.api.portfolio import router as portfolio_router

app = FastAPI(
    title="QuantLab API",
    description="Local-first quantitative research platform",
    version="1.0.0",
)

app.include_router(datasets_router)
app.include_router(experiments_router)
app.include_router(portfolio_router)


@app.get("/")
def health_check():
    return {
        "status": "online",
        "application": "QuantLab",
    }
