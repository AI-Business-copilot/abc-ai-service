"""HTTP layer of the v2 forecast API; mounted by service.py next to the legacy v1 endpoint."""

import hmac
import json
import logging
import os
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Request

from abcml.model import artifact
from abcml.serving.engine import Engine, EngineConfig
from abcml.serving.schemas import PriceResponseRequest, RequestV2

logger = logging.getLogger("forecast.v2")
router = APIRouter()


def load_engine(directory: Path) -> Engine:
    """Load a model artifact and, if present, `serving.json` (gate ratio, confidence cuts) next to it."""
    predictor = artifact.load(directory)
    settings_path = directory / "serving.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    config = EngineConfig(**{**EngineConfig().__dict__, **{key: tuple(value) if isinstance(value, list) else value
                                                           for key, value in settings.items()}})
    metadata = predictor.metadata
    version = f"{metadata['variant']}-{metadata['checksums']['model.txt'][:12]}"
    return Engine(predictor, config, version)


def load_into(app) -> None:
    """Fill app.state.engine_v2 and app.state.error_v2 from MODEL_V2_DIR."""
    app.state.engine_v2 = None
    app.state.error_v2 = "MODEL_V2_DIR is not configured"
    directory = os.environ.get("MODEL_V2_DIR")
    if not directory:
        return
    try:
        app.state.engine_v2 = load_engine(Path(directory))
        app.state.error_v2 = None
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        app.state.error_v2 = f"Model v2 could not be loaded: {error}"
        logger.error("%s", app.state.error_v2)


def health(app) -> dict:
    engine = getattr(app.state, "engine_v2", None)
    return {"ready": engine is not None, "model_version": engine.model_version if engine else None}


def _authorised_engine(request: Request, x_forecast_token: str | None) -> Engine:
    token = os.environ.get("FORECAST_API_TOKEN")
    if not token:
        raise HTTPException(503, "Forecast service authentication is not configured")
    if not x_forecast_token or not hmac.compare_digest(token.encode(), x_forecast_token.encode()):
        raise HTTPException(401, "Invalid forecast service token")
    engine = getattr(request.app.state, "engine_v2", None)
    if engine is None:
        raise HTTPException(503, "Forecast model v2 is unavailable")
    return engine


@router.post("/v2/forecasts:predict")
def predict(body: RequestV2, request: Request, x_forecast_token: str | None = Header(default=None)):
    engine = _authorised_engine(request, x_forecast_token)
    if len({item.variant_id for item in body.variants}) != len(body.variants):
        raise HTTPException(422, "Duplicate variant_id")
    return engine.run(body)


@router.post("/v2/forecasts:price-response")
def price_response(body: PriceResponseRequest, request: Request, x_forecast_token: str | None = Header(default=None)):
    engine = _authorised_engine(request, x_forecast_token)
    return engine.price_response(body)
