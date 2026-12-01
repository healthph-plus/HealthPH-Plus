"""Serve with python -m healthph_forecasting.api."""

import argparse
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException

from .engine import OutbreakForecaster
from .errors import RequestedModelFitError
from .schemas import ForecastRequest, ForecastResponse

logger = logging.getLogger(__name__)


def create_app(forecaster_factory=OutbreakForecaster):
    @asynccontextmanager
    async def lifespan(app):
        app.state.forecaster = forecaster_factory()
        try:
            yield
        finally:
            app.state.forecaster = None

    app = FastAPI(title="HealthPH+ Outbreak Forecasting", version="1.0.0", lifespan=lifespan)
    app.state.forecaster = None

    def get_forecaster():
        if app.state.forecaster is None:
            raise HTTPException(status_code=503, detail="Forecasting service is not ready")
        return app.state.forecaster

    @app.get("/health/live")
    def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready():
        return {"status": "ready", "forecast_version": get_forecaster().forecast_version}

    @app.post("/v1/outbreak/forecast", response_model=ForecastResponse)
    def forecast(body: ForecastRequest):
        forecaster = get_forecaster()
        try:
            return ForecastResponse.model_validate(
                forecaster.forecast([row.model_dump() for row in body.observations], model=body.model)
            )
        except RequestedModelFitError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception:
            logger.exception("Outbreak forecasting failed")
            raise HTTPException(status_code=500, detail="Outbreak forecasting failed") from None

    return app


app = create_app()


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Forecast sampled disease-post counts on CPU")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8004)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
