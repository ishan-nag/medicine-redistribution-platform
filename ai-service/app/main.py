from fastapi import FastAPI

from app.cleanup import sanitize_predict_request
from app.model import RiskPredictor
from app.schemas import PredictRequest, PredictResponse

app = FastAPI(title="Medicine Expiry Risk Service", version="0.2.0")
predictor = RiskPredictor()


@app.get("/health")
def health() -> dict[str, bool | str]:
    return {"status": "ok", "model_loaded": predictor.model_loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    clean = sanitize_predict_request(payload)
    risk, fallback_used = predictor.predict(clean)
    return PredictResponse(risk=risk, fallback_used=fallback_used)
