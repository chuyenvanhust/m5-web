#backend\main.py
"""
M5 Web — FastAPI Backend
Chạy: uvicorn backend.main:app --reload --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routers import data, forecast, benchmark

app = FastAPI(
    title="M5 Forecasting Web API",
    description="API cho phép chạy dự báo trên dataset M5 với nhiều model khác nhau",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router)
app.include_router(forecast.router)
app.include_router(benchmark.router)

@app.get("/")
def root():
    return {"status": "ok", "message": "M5 Forecasting API"}


@app.get("/health")
def health():
    return {"status": "healthy"}
