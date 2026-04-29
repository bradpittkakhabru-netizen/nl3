import logging
import time
import uuid

from fastapi import FastAPI
from pydantic import BaseModel

from predictor import predict_case

# Set up logging so we can see what's happening
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Relevant Priors API")


# ── Request/Response schemas ──
# These match the exact JSON format the evaluator sends and expects back

class Study(BaseModel):
    study_id: str
    study_description: str
    study_date: str


class Case(BaseModel):
    case_id: str
    patient_id: str | None = None
    patient_name: str | None = None
    current_study: Study
    prior_studies: list[Study]


class PredictionRequest(BaseModel):
    challenge_id: str | None = None
    schema_version: int | None = None
    generated_at: str | None = None
    cases: list[Case]


class Prediction(BaseModel):
    case_id: str
    study_id: str
    predicted_is_relevant: bool


class PredictionResponse(BaseModel):
    predictions: list[Prediction]


# ── Endpoints ──

@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    request_id = str(uuid.uuid4())[:8]
    start = time.time()

    total_cases = len(request.cases)
    total_priors = sum(len(c.prior_studies) for c in request.cases)
    logger.info(f"[{request_id}] Received {total_cases} cases, {total_priors} priors")

    all_predictions = []

    for case in request.cases:
        priors_dicts = [
            {"study_id": p.study_id, "study_description": p.study_description}
            for p in case.prior_studies
        ]
        case_preds = predict_case(
            curr_desc=case.current_study.study_description,
            priors=priors_dicts,
        )
        for pred in case_preds:
            all_predictions.append(
                Prediction(
                    case_id=case.case_id,
                    study_id=pred["study_id"],
                    predicted_is_relevant=pred["predicted_is_relevant"],
                )
            )

    elapsed = time.time() - start
    logger.info(f"[{request_id}] Returned {len(all_predictions)} predictions in {elapsed:.1f}s")

    return PredictionResponse(predictions=all_predictions)