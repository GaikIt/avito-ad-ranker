import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DB_PATH = Path("data/processed/avito_pairs.db")
SQL_PATH = Path("sql/build_features.sql")
TEXT_FEATS_PATH = Path("data/processed/text_sim_features.parquet")
MODELS_DIR = Path("models")

CAT_COLS: list[str] = [
    "base_category_name",
    "cand_category_name",
    "base_subcategory_name",
    "cand_subcategory_name",
    "base_param1",
    "cand_param1",
]

BASE_NUM_COLS: list[str] = [
    "base_price",
    "cand_price",
    "base_to_subcat_price_ratio",
    "base_count_images",
    "cand_count_images",
    "images_count_diff",
    "is_same_location",
    "is_same_category",
    "is_same_param1",
    "is_same_param2",
    "base_params_count",
    "cand_params_count",
    "common_params_keys_count",
    "exact_params_matches_count",
    "base_title_len",
    "cand_title_len",
    "base_desc_len",
    "cand_desc_len",
]

TEXT_NUM_COLS: list[str] = [
    "title_emb_cosine",
    "desc_emb_cosine",
]


def load_dataset() -> tuple[pd.DataFrame, list[str], bool]:
    query = SQL_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    has_text_feats = False
    num_cols = list(BASE_NUM_COLS)

    if TEXT_FEATS_PATH.exists():
        text_df = pd.read_parquet(TEXT_FEATS_PATH).drop_duplicates(
            subset=["base_item_id", "cand_item_id"]
        )
        df = df.merge(text_df, on=["base_item_id", "cand_item_id"], how="inner")
        for col in TEXT_NUM_COLS:
            df[col] = df[col].fillna(0.0)
        num_cols.extend(TEXT_NUM_COLS)
        has_text_feats = True

    return df, num_cols, has_text_feats


def evaluate(y_true: pd.Series, y_prob: Any) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
    }


def main() -> None:
    df, num_cols, has_text_feats = load_dataset()
    feature_cols = CAT_COLS + num_cols
    X = df[feature_cols].copy()
    y = df["target"].astype(int)

    for c in CAT_COLS:
        X[c] = X[c].astype(str)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
    baseline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    baseline.fit(X_train, y_train)
    baseline_test_metrics = evaluate(y_test, baseline.predict_proba(X_test)[:, 1])

    cb_model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.06,
        depth=6,
        eval_metric="AUC",
        random_seed=42,
        verbose=100,
    )
    cb_model.fit(
        X_train,
        y_train,
        cat_features=CAT_COLS,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
    )
    cb_test_metrics = evaluate(y_test, cb_model.predict_proba(X_test)[:, 1])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, MODELS_DIR / "baseline_logreg.joblib")
    cb_model.save_model(str(MODELS_DIR / "catboost_ranker.cbm"))

    metrics = {
        "rows_total": int(len(df)),
        "used_text_embedding_features": has_text_feats,
        "positive_rate": round(float(y.mean()), 4),
        "baseline_logreg_test": baseline_test_metrics,
        "catboost_test": cb_test_metrics,
    }
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Итоговые метрики на test ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()