import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from app.language import MODEL as QWEN
from app.support import EMBED_MODEL, RERANK_MODEL, Assistant
from mlops.monitoring import Metrics
from src.artifacts import load_pipeline
from src.features import build_features


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: datetime
    city: Literal["Bengaluru", "Delhi", "Mumbai", "Hyderabad", "Pune"]
    # Upper bounds reject absurd values well above anything in the data.
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=200_000)
    distance_km: float = Field(gt=0, le=100)
    prep_time_min: float = Field(gt=0, le=180)
    rider_load: int = Field(ge=0, le=30)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "wallet", "cod"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000, pattern=r"\S")


ETA = "/predict/eta"
CANCEL = "/predict/cancel-risk"
ASK = "/support/ask"


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.metrics = Metrics()
    state.models = {}
    state.info = {}
    rule = Path("models/cancel_threshold.json")
    state.threshold = json.loads(rule.read_text())["threshold"]
    for endpoint, name in [(ETA, "eta"), (CANCEL, "cancel")]:
        path = Path(f"models/{name}_pipeline.joblib")
        pipeline = load_pipeline(path)  # SHA-256 checked before unpickling
        if (
            pipeline[0].func is not build_features
            or not pipeline[0].kw_args["freq_counts"]
        ):
            raise ValueError("Missing training transform")
        state.models[endpoint] = pipeline
        version = hashlib.sha256(
            path.read_bytes() + (rule.read_bytes() if endpoint == CANCEL else b"")
        ).hexdigest()[:12]
        state.info[endpoint] = dict(
            name=type(pipeline[-1]).__name__,
            version=version,
            features=list(Order.model_fields),
            encoded_features=pipeline[1].get_feature_names_out().tolist(),
        )
    state.assistant = Assistant()
    config = Path("data/support_config.json").read_bytes()
    state.info[ASK] = dict(
        name=f"{EMBED_MODEL} + {RERANK_MODEL} + {QWEN}",
        version=hashlib.sha256(config).hexdigest()[:12],
        features=["question"],
        available=state.assistant.retriever is not None,
        unavailable_reason=state.assistant.error,  # category only, no exception text
    )
    yield


app = FastAPI(title="Order Intelligence", lifespan=lifespan)


@app.middleware("http")
async def monitor(request: Request, call_next):
    endpoint = request.url.path
    if endpoint not in app.state.info or request.method != "POST":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        prediction, confidence = getattr(request.state, "result", (None, None))
        app.state.metrics.record(
            endpoint,
            app.state.info[endpoint]["version"],
            prediction,
            confidence,
            (time.perf_counter() - start) * 1000,
            status,
        )


@app.get("/")
def root():
    return {"message": "Welcome to Order Intelligence"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return app.state.info


@app.post(ETA)
def eta(x: Order, request: Request):
    value = float(app.state.models[ETA].predict(pd.DataFrame([x.model_dump()]))[0])
    request.state.result = (value, None)
    return dict(eta_minutes=value, model_version=app.state.info[ETA]["version"])


@app.post(CANCEL)
def cancel(x: Order, request: Request):
    score = float(
        app.state.models[CANCEL].predict_proba(pd.DataFrame([x.model_dump()]))[0, 1]
    )
    flag = int(score >= app.state.threshold)
    request.state.result = (
        {"flag": flag, "score": score},
        score if flag else 1 - score,
    )
    return dict(
        cancel_probability=score,
        flag=flag,
        threshold=app.state.threshold,
        model_version=app.state.info[CANCEL]["version"],
    )


@app.post(ASK)
def support(x: Question, request: Request):
    result = app.state.assistant.answer(x.question)
    request.state.result = (
        "refused" if result["refused"] else "answered",
        result.get("similarity"),
    )
    return result
