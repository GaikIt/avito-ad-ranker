from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("models/catboost_ranker.cbm")

app = FastAPI(title="Avito Ad Pair Ranker API", version="1.0.0")
model = CatBoostClassifier()
if MODEL_PATH.exists():
    model.load_model(str(MODEL_PATH))


class PairFeatures(BaseModel):
    base_category_name: str
    cand_category_name: str
    base_subcategory_name: str
    cand_subcategory_name: str
    base_param1: str = "unknown"
    cand_param1: str = "unknown"
    base_price: float
    cand_price: float
    base_to_subcat_price_ratio: float = 1.0
    base_count_images: int = 1
    cand_count_images: int = 1
    images_count_diff: int = 0
    is_same_location: int = 1
    is_same_category: int = 1
    is_same_param1: int = 1
    is_same_param2: int = 1
    base_params_count: int = 5
    cand_params_count: int = 5
    common_params_keys_count: int = 4
    exact_params_matches_count: int = 3
    base_title_len: int = 25
    cand_title_len: int = 25
    base_desc_len: int = 100
    cand_desc_len: int = 100
    title_emb_cosine: float = 0.0
    desc_emb_cosine: float = 0.0


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(pair: PairFeatures) -> dict[str, float | int]:
    row = pd.DataFrame([pair.model_dump()])
    prob = float(model.predict_proba(row)[0, 1])
    return {
        "match_probability": round(prob, 4),
        "is_strong_match": int(prob >= 0.5),
    }